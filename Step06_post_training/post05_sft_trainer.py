"""Shared masked Cross Entropy + Global Token Mean for post-training."""
from time import perf_counter

import torch
import torch.distributed as dist

from Step04_training_pipeline.pipeline02_loss import compute_loss
from Step04_training_pipeline.pipeline07_base_trainer import BaseTrainer
from Step04_training_pipeline.pipeline10_monitor import TrainingMonitor


class SFTMonitor(TrainingMonitor):
    FIELDS = TrainingMonitor.FIELDS + ("supervised_tokens", "supervised_tokens_per_s")


class SFTTrainer(BaseTrainer):
    def __init__(self, model, train_loader, val_loader, optimizers, config,
                 dataset_sha256, tokenizer_sha256, task_identity):
        if set(optimizers) != {"adamw"} or config.gradient_communication != "fp32":
            raise ValueError("SFT v1 requires AdamW and FP32 gradient communication")
        if not task_identity or not dataset_sha256 or not tokenizer_sha256:
            raise ValueError("SFT requires task, dataset and tokenizer identity")
        super().__init__(model, train_loader, val_loader, optimizers, config,
                         dataset_sha256, tokenizer_sha256, task_identity=task_identity)
        if not self.cyclic:
            raise ValueError("SFT requires matching cyclic sampler")

    def train_step(self):
        """先累计未归一化梯度；DDP 默认平均后乘 W/N，再 clip、更新。"""
        started = perf_counter()
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        token_count = torch.zeros((), dtype=torch.int64, device=self.device)
        accumulation = self.config.gradient_accumulation_steps
        for micro in range(accumulation):
            x, y = self._get_batch()
            token_count += (y != -100).sum()
            sync = self._sync_context(micro, accumulation)
            with sync:
                with self._attention_context(), torch.autocast(self.device.type, dtype=self.amp_dtype,
                                                                enabled=self.amp_dtype is not None):
                    loss = compute_loss(self.model(x), y, reduction="sum")
                # sum 对局部全 ignore labels 返回 0，而不是 mean 的 NaN。
                loss.backward()
            loss_sum += loss.detach().double()
        if self.distributed:
            dist.all_reduce(token_count, group=self.dp_group)
            dist.all_reduce(loss_sum, group=self.dp_group)
        count = int(token_count.item())
        if count == 0:
            self.model.zero_grad(set_to_none=True)
            raise ValueError("No supervised tokens in global optimizer step")
        # DDP 已除以 world_size；恢复全局 sum 再除以全局监督 Token 数。
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.mul_(self.dp_size / count)
        grad_norm = self._optimizer_step()
        loss_value = loss_sum.item() / count
        grad_value = grad_norm.item()
        return {"train_loss": loss_value, "grad_norm": grad_value,
                "adamw_lr": self.optimizers["adamw"].param_groups[0]["lr"],
                "supervised_tokens": count,
                "supervised_tokens_per_s": count / max(perf_counter() - started, 1e-12)}

    def save(self, path):
        self.save_checkpoint(path)

    def resume(self, path):
        self.load_checkpoint(path)

    def _print_training(self, step, metrics):
        stage = "Mid-training" if self.task_identity.get("stage") == "mid_training" else "SFT"
        print(f"{stage} Step {step}/{self.config.max_steps} | Loss {metrics['train_loss']:.4f} | "
              f"Supervised tokens {metrics['supervised_tokens']} | LR {metrics['adamw_lr']:.2e}", flush=True)

    def _print_validation(self, step, metrics):
        stage = "Mid-training" if self.task_identity.get("stage") == "mid_training" else "SFT"
        print(f"{stage} validation step {step}: {metrics}", flush=True)

    def train(self, *, stop_after_step=None, monitor=None):
        self._train_loop(stop_after_step=stop_after_step, monitor=monitor)


PostTrainingTrainer = SFTTrainer
PostTrainingMonitor = SFTMonitor
