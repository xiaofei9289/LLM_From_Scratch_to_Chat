from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from Step02_data.data06_data_loader import InfiniteCyclicBatchSampler

from .pipeline01_configure import TrainingConfig
from .pipeline02_loss import compute_loss
from .pipeline04_scheduler import update_learning_rates
from .pipeline05_checkpoint import (
    save_checkpoint, load_checkpoint, capture_rng_state, restore_rng_state
)
from .pipeline06_evaluator import evaluate


class Trainer:

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        optimizers: dict[str, Optimizer],
        config: TrainingConfig,
        dataset_sha256: str | None = None,
        tokenizer_sha256: str | None = None,
    ):
        # 1. Training Components
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizers = optimizers
        self.config = config
        self.dataset_sha256 = dataset_sha256
        # 固定本次训练已校验的 Tokenizer 身份，不随磁盘文件变化。
        self.tokenizer_sha256 = tokenizer_sha256
        if config.tokenizer_path is not None and tokenizer_sha256 is None:
            raise ValueError("缺少训练开始时校验过的 Tokenizer 指纹。")

        # 2. Runtime
        self.device = next(model.parameters()).device

        # 当前基础版本只支持 FP32 训练
        if config.precision != "fp32":
            raise ValueError("Trainer currently supports FP32 only.")

        self.cyclic = isinstance(train_loader.batch_sampler, InfiniteCyclicBatchSampler)
        self.data_schedule = "infinite_cyclic_v1" if self.cyclic else "fixed_epoch_v1"

        if self.cyclic:
            if train_loader.batch_sampler.batch_size != config.micro_batch_size:
                raise ValueError("Training batch size mismatch.")
        elif len(train_loader) == 0:
            raise ValueError("Training DataLoader is empty.")

        # 3. Training Progress
        self.global_step = 0
        self.train_iter = None

    def _get_batch(self):
        """循环获取训练 Batch。"""

        if self.train_iter is None:
            self.train_iter = iter(self.train_loader)

        if self.cyclic:
            input_ids, labels = next(self.train_iter)
        else:
            # 保留普通有限 DataLoader 的原有行为。
            try:
                input_ids, labels = next(self.train_iter)
            except StopIteration:
                self.train_iter = iter(self.train_loader)
                input_ids, labels = next(self.train_iter)

        input_ids = input_ids.to(
            self.device, non_blocking=True
        )

        labels = labels.to(
            self.device, non_blocking=True
        )

        return input_ids, labels

    def train_step(self) -> dict:
        """执行一次完整的模型参数更新。"""

        self.model.train()

        # 1. Zero Grad
        self.model.zero_grad(set_to_none=True)

        accumulation_steps = (
            self.config.gradient_accumulation_steps
        )

        total_loss = torch.zeros(
            (), device=self.device
        )

        # 2. Gradient Accumulation
        for _ in range(accumulation_steps):

            input_ids, labels = self._get_batch()

            # Forward
            logits = self.model(input_ids)

            # Loss
            loss = compute_loss(logits, labels)

            # Backward
            scaled_loss = loss / accumulation_steps
            scaled_loss.backward()

            total_loss += loss.detach()

        # 3. Gradient Clipping
        grad_norm = clip_grad_norm_(
            self.model.parameters(),
            self.config.grad_clip,
            error_if_nonfinite=True,
        )

        # 4. Learning Rate Schedule
        update_learning_rates(
            self.optimizers,
            self.global_step,
            self.config,
        )

        # 5. Optimizer Step
        for optimizer in self.optimizers.values():
            optimizer.step()

        # 6. Update Training Progress
        self.global_step += 1

        # 7. Training Metrics
        return {
            "train_loss": (
                total_loss / accumulation_steps
            ).item(),

            "grad_norm": grad_norm.item(),

            "adamw_lr": (
                self.optimizers["adamw"]
                .param_groups[0]["lr"]
            ),

            "muon_lr": (
                self.optimizers["muon"]
                .param_groups[0]["lr"]
            ),
        }


    def save_checkpoint(self, path: str | Path):
        """保存当前训练状态。"""

        save_checkpoint(
            path=path,
            model=self.model,
            optimizers=self.optimizers,
            global_step=self.global_step,
            train_config=self.config,
            dataset_sha256=self.dataset_sha256,
            tokenizer_sha256=self.tokenizer_sha256,
            data_schedule=self.data_schedule,
        )


    def load_checkpoint(self, path: str | Path):
        """恢复训练状态，并定位到下一个 Batch。"""

        self.global_step = load_checkpoint(
            path=path,
            model=self.model,
            optimizers=self.optimizers,
            train_config=self.config,
            dataset_sha256=self.dataset_sha256,
            tokenizer_sha256=self.tokenizer_sha256,
            data_schedule=self.data_schedule,
        )

        if self.cyclic:
            # 只按实际完成的训练步数定位，不使用可能提前预取的采样位置。
            self.train_loader.batch_sampler.start_position = (
                self.global_step
                * self.config.gradient_accumulation_steps
                * self.config.micro_batch_size
            )
            self.train_iter = None
            return

        # 普通有限 DataLoader：保留旧版恢复方式。
        # 先暂存恢复后的随机状态。跳过 Batch 时不应该改变它。
        saved_rng = capture_rng_state()

        consumed_batches = self.global_step * self.config.gradient_accumulation_steps
        batches_to_skip = consumed_batches % len(self.train_loader)

        # 恰好读完整轮时，下次 _get_batch 会自动开始新的一轮。
        self.train_iter = None
        if batches_to_skip > 0:
            self.train_iter = iter(self.train_loader)
            for _ in range(batches_to_skip):
                next(self.train_iter)

        # 重新定位 DataLoader 后，再恢复原来的随机状态。
        restore_rng_state(saved_rng)


    def train(self):
        """执行完整的 Training Loop。"""

        while self.global_step < self.config.max_steps:

            # 1. Training Step
            metrics = self.train_step()

            step = self.global_step
            is_final_step = step == self.config.max_steps

            # 2. Logging
            if (
                step == 1
                or step % self.config.log_interval == 0
                or is_final_step
            ):
                print(
                    f"Step {step}/{self.config.max_steps} | "
                    f"Loss: {metrics['train_loss']:.4f} | "
                    f"Grad Norm: {metrics['grad_norm']:.4f} | "
                    f"AdamW LR: {metrics['adamw_lr']:.2e} | "
                    f"Muon LR: {metrics['muon_lr']:.2e}"
                )

            # 3. Evaluation
            if self.val_loader is not None and (
                step % self.config.eval_interval == 0
                or is_final_step
            ):
                val_metrics = evaluate(
                    model=self.model,
                    dataloader=self.val_loader,
                    device=self.device,
                    max_batches=self.config.eval_batches,
                )

                print(
                    f"Step {step} | "
                    f"Val Loss: {val_metrics['val_loss']:.4f} | "
                    f"PPL: {val_metrics['perplexity']:.4f}"
                )

            # 4. Checkpoint
            if (
                step % self.config.checkpoint_interval == 0
                or is_final_step
            ):
                path = (
                    Path(self.config.checkpoint_dir)
                    / f"checkpoint_step_{step}.pt"
                )

                self.save_checkpoint(path)

        print("Training completed.")