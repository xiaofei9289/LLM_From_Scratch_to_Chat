from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.utils import clip_grad_norm_
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from Step02_data.data06_data_loader import InfiniteCyclicBatchSampler

from .pipeline01_configure import TrainingConfig
from .pipeline04_scheduler import update_learning_rates
from .pipeline05_checkpoint import (
    save_checkpoint, load_checkpoint, capture_rng_state, preserve_rng_state, prune_checkpoints
)
from .pipeline06_evaluator import evaluate
from .pipeline09_parallelism.parallel02_runtime import run_on_main


class BaseTrainer:
    """Shared training infrastructure; subclasses retain task-specific train_step math."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        optimizers: dict[str, Optimizer],
        config: TrainingConfig,
        dataset_sha256: str | None = None,
        tokenizer_sha256: str | None = None,
        *, task_identity: dict | None = None,
    ):
        # 1. Training Components
        self.model = model
        self.distributed = isinstance(model, DDP)
        self.raw_model = model.module if self.distributed else model
        self.dp_group = model.process_group if self.distributed else None
        if self.distributed and self.dp_group is not dist.group.WORLD:
            raise ValueError("DDP-only Trainer requires the default process group.")
        self.dp_rank = dist.get_rank(self.dp_group) if self.distributed else 0
        self.dp_size = dist.get_world_size(self.dp_group) if self.distributed else 1
        self.is_main = self.dp_rank == 0
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizers = optimizers
        self.config = config
        self.dataset_sha256 = dataset_sha256
        # 固定本次训练已校验的 Tokenizer 身份，不随磁盘文件变化。
        self.tokenizer_sha256 = tokenizer_sha256
        self.task_identity = task_identity
        if config.tokenizer_path is not None and tokenizer_sha256 is None:
            raise ValueError("缺少训练开始时校验过的 Tokenizer 指纹。")

        # 2. Runtime
        self.device = next(model.parameters()).device
        if config.deterministic and (not torch.are_deterministic_algorithms_enabled()
                                     or torch.is_deterministic_algorithms_warn_only_enabled()):
            raise ValueError("Configure deterministic runtime before constructing Trainer.")

        # AMP 仅控制算子计算精度，不转换模型主权重。
        self.amp_dtype = torch.bfloat16 if config.precision == "bf16" else None
        if self.amp_dtype is not None and self.device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("BF16 requires native CUDA BF16 support.")
        if config.flash_attention and self.device.type != "cuda":
            raise ValueError("Forced FlashAttention requires CUDA.")
        configure_runtime = getattr(self.raw_model, "configure_runtime", None)
        if not callable(configure_runtime):
            raise TypeError("Training model must provide configure_runtime().")
        configure_runtime(native_gqa=config.native_gqa, bf16_residual=config.bf16_residual)

        self.cyclic = isinstance(train_loader.batch_sampler, InfiniteCyclicBatchSampler)
        self.data_schedule = ("sft_cyclic_v1" if task_identity is not None else
                              "infinite_cyclic_v1" if self.cyclic else "fixed_epoch_v1")
        # 当前只支持 Native DDP，TP=PP=1。
        self.parallel_topology = (
            {"strategy": "ddp", "dp_size": self.dp_size, "tp_size": 1,
             "pp_size": 1, "device_type": self.device.type}
            if self.distributed else None
        )
        if self.distributed and not self.cyclic:
            raise ValueError("DDP strict resume requires InfiniteCyclicBatchSampler.")

        if self.cyclic:
            sampler = train_loader.batch_sampler
            if sampler.batch_size != config.micro_batch_size:
                raise ValueError("Training batch size mismatch.")
            if (sampler.rank, sampler.world_size) != (self.dp_rank, self.dp_size):
                raise ValueError("Training sampler DP rank or size mismatch.")
        elif len(train_loader) == 0:
            raise ValueError("Training DataLoader is empty.")

        # 3. Training Progress
        self.global_step = 0
        self.train_iter = None

    def _attention_context(self):
        # 自动 SDPA 为默认；强制 Flash 用于 CUDA 性能验收，不静默回退。
        return sdpa_kernel(SDPBackend.FLASH_ATTENTION) if self.config.flash_attention else nullcontext()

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

    def _sync_context(self, micro_step, accumulation_steps):
        # Covers both forward and backward on all but the last micro-batch.
        return self.model.no_sync() if self.distributed and micro_step < accumulation_steps - 1 else nullcontext()

    def _optimizer_step(self):
        grad_norm = clip_grad_norm_(self.model.parameters(), self.config.grad_clip, error_if_nonfinite=True)
        update_learning_rates(self.optimizers, self.global_step, self.config)
        for optimizer in self.optimizers.values():
            optimizer.step()
        self.global_step += 1
        return grad_norm

    def run_on_main(self, action, description):
        """所有 Rank 在同一边界调用；Rank 0 执行并广播失败原因。"""
        return run_on_main(action, description, distributed=self.distributed, return_result=False)

    def save_checkpoint(self, path: str | Path):
        """保存当前训练状态。"""

        rank_states = None
        if self.distributed:
            # 所有 Rank 都必须进入保存函数；只有 Rank 0 写文件。
            rank_states = [None] * self.dp_size if self.is_main else None
            dist.gather_object(
                capture_rng_state(self.device), rank_states,
                dst=dist.get_global_rank(self.dp_group, 0), group=self.dp_group,
            )

        self.run_on_main(lambda: save_checkpoint(
            path=path, model=self.raw_model, optimizers=self.optimizers,
            global_step=self.global_step, train_config=self.config,
            dataset_sha256=self.dataset_sha256, tokenizer_sha256=self.tokenizer_sha256,
            data_schedule=self.data_schedule, parallel_topology=self.parallel_topology,
            rank_rng_states=rank_states, task_identity=self.task_identity,
        ), "Distributed checkpoint save" if self.distributed else "Checkpoint save")

    def load_checkpoint(self, path: str | Path):
        """恢复训练状态，并定位到下一个 Batch。"""

        # 共享文件系统：各 Rank 直接读取同一份完整 Checkpoint。
        self.global_step = load_checkpoint(
            path=path,
            model=self.raw_model,
            optimizers=self.optimizers,
            train_config=self.config,
            dataset_sha256=self.dataset_sha256,
            tokenizer_sha256=self.tokenizer_sha256,
            data_schedule=self.data_schedule,
            parallel_topology=self.parallel_topology,
            dp_rank=self.dp_rank,
            device=self.device,
            task_identity=self.task_identity,
        )

        if self.cyclic:
            # 只按实际完成的训练步数定位，不使用可能提前预取的采样位置。
            self.train_loader.batch_sampler.start_position = (
                self.global_step
                * self.config.gradient_accumulation_steps
                * self.config.micro_batch_size
                * self.dp_size
            )
            self.train_iter = None
            return

        # 普通有限 DataLoader：保留旧版恢复方式。
        # 先暂存恢复后的随机状态。跳过 Batch 时不应该改变它。
        with preserve_rng_state():
            consumed_batches = self.global_step * self.config.gradient_accumulation_steps
            batches_to_skip = consumed_batches % len(self.train_loader)
            self.train_iter = None
            if batches_to_skip > 0:
                self.train_iter = iter(self.train_loader)
                for _ in range(batches_to_skip):
                    next(self.train_iter)


    def _print_training(self, step, metrics):
        raise NotImplementedError

    def _print_validation(self, step, metrics):
        raise NotImplementedError

    def _train_loop(self, *, save_checkpoints=True, monitor=None, stop_after_step=None):
        end_step = self.config.max_steps if stop_after_step is None else stop_after_step
        if stop_after_step is not None and (not save_checkpoints or type(end_step) is not int
                                           or not self.global_step < end_step < self.config.max_steps):
            raise ValueError("Pause requires a checkpoint and start_step < stop_after_step < max_steps.")
        while self.global_step < end_step:
            if monitor is not None:
                monitor.start_step()
            metrics = self.train_step()
            step = self.global_step
            should_log = step == 1 or step % self.config.log_interval == 0 or step == end_step
            if monitor is not None:
                monitor.end_step(metrics, should_log)
            if self.is_main and should_log:
                self._print_training(step, metrics)
            if step % self.config.eval_interval == 0 or step == self.config.max_steps:
                def evaluate_main():
                    if self.val_loader is None:
                        return
                    with self._attention_context():
                        result = evaluate(self.raw_model, self.val_loader, self.device,
                                          self.config.eval_batches, self.amp_dtype)
                    if monitor is not None:
                        monitor.evaluation(result)
                    self._print_validation(step, result)
                self.run_on_main(evaluate_main, "Validation")
            if save_checkpoints and (step % self.config.checkpoint_interval == 0 or step == end_step):
                path = Path(self.config.checkpoint_dir) / f"checkpoint_step_{step}.pt"
                self.save_checkpoint(path)
                if self.config.keep_last_n_checkpoints is not None:
                    self.run_on_main(lambda: prune_checkpoints(path.parent, self.config.keep_last_n_checkpoints),
                                     "Checkpoint retention")
        if monitor is not None:
            monitor.finish()
