"""独立 SFT Loop：Assistant-only Cross Entropy + Global Token Mean。"""
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_

from Step02_data.data06_data_loader import InfiniteCyclicBatchSampler
from Step04_training_pipeline.pipeline02_loss import compute_loss
from Step04_training_pipeline.pipeline04_scheduler import update_learning_rates
from Step04_training_pipeline.pipeline05_checkpoint import (
    save_checkpoint, load_checkpoint, capture_rng_state, prune_checkpoints,
)
from Step04_training_pipeline.pipeline06_evaluator import evaluate
from Step04_training_pipeline.pipeline10_monitor import TrainingMonitor


class SFTMonitor(TrainingMonitor):
    # 原监控不变；tokens_seen/tokens_per_s 仍是计算位置数，而非监督 token。
    FIELDS = TrainingMonitor.FIELDS + ("supervised_tokens", "supervised_tokens_per_s")


class SFTTrainer:
    def __init__(self, model, train_loader, val_loader, optimizers, config,
                 dataset_sha256, tokenizer_sha256, task_identity):
        self.model = model
        self.distributed = isinstance(model, DDP)
        self.raw_model = model.module if self.distributed else model
        self.dp_group = model.process_group if self.distributed else None
        self.dp_rank = dist.get_rank(self.dp_group) if self.distributed else 0
        self.dp_size = dist.get_world_size(self.dp_group) if self.distributed else 1
        self.is_main = self.dp_rank == 0
        self.device = next(model.parameters()).device
        self.config = config
        self.train_loader, self.val_loader = train_loader, val_loader
        self.optimizers = optimizers
        self.dataset_sha256, self.tokenizer_sha256 = dataset_sha256, tokenizer_sha256
        self.task_identity = task_identity
        self.cyclic = isinstance(train_loader.batch_sampler, InfiniteCyclicBatchSampler)
        self.data_schedule = "sft_cyclic_v1"
        self.parallel_topology = ({"strategy": "ddp", "dp_size": self.dp_size,
                                   "tp_size": 1, "pp_size": 1, "device_type": self.device.type}
                                  if self.distributed else None)
        if not self.cyclic or (train_loader.batch_sampler.rank, train_loader.batch_sampler.world_size,
                train_loader.batch_sampler.batch_size) != (self.dp_rank, self.dp_size, config.micro_batch_size):
            raise ValueError("SFT requires matching cyclic sampler")
        if set(optimizers) != {"adamw"} or config.gradient_communication != "fp32":
            raise ValueError("SFT v1 requires AdamW and FP32 gradient communication")
        if config.deterministic and (not torch.are_deterministic_algorithms_enabled()
                                     or torch.is_deterministic_algorithms_warn_only_enabled()):
            raise ValueError("Configure deterministic runtime first")
        self.amp_dtype = torch.bfloat16 if config.precision == "bf16" else None
        if self.amp_dtype and self.device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("BF16 requires native CUDA BF16 support")
        if config.flash_attention and self.device.type != "cuda":
            raise ValueError("Forced FlashAttention requires CUDA")
        configure_runtime = getattr(self.raw_model, "configure_runtime", None)
        if not callable(configure_runtime):
            raise TypeError("SFT model must provide configure_runtime().")
        configure_runtime(native_gqa=config.native_gqa, bf16_residual=config.bf16_residual)
        self.global_step = 0
        self.train_iter = None

    def _attention_context(self):
        return sdpa_kernel(SDPBackend.FLASH_ATTENTION) if self.config.flash_attention else nullcontext()

    def train_step(self):
        """先累计未归一化梯度；DDP 默认平均后乘 W/N，再 clip、更新。"""
        started = perf_counter()
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        if self.train_iter is None:
            self.train_iter = iter(self.train_loader)
        loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        token_count = torch.zeros((), dtype=torch.int64, device=self.device)
        accumulation = self.config.gradient_accumulation_steps
        for micro in range(accumulation):
            x, y = next(self.train_iter)
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            token_count += (y != -100).sum()
            sync = self.model.no_sync() if self.distributed and micro < accumulation - 1 else nullcontext()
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
        grad_norm = clip_grad_norm_(self.model.parameters(), self.config.grad_clip, error_if_nonfinite=True)
        update_learning_rates(self.optimizers, self.global_step, self.config)
        self.optimizers["adamw"].step()
        self.global_step += 1
        loss_value = loss_sum.item() / count
        grad_value = grad_norm.item()
        return {"train_loss": loss_value, "grad_norm": grad_value,
                "adamw_lr": self.optimizers["adamw"].param_groups[0]["lr"],
                "supervised_tokens": count,
                "supervised_tokens_per_s": count / max(perf_counter() - started, 1e-12)}

    def run_on_main(self, action, description):
        result = [None]
        if self.is_main:
            try:
                action()
            except Exception as exc:
                if not self.distributed:
                    raise
                result[0] = f"{type(exc).__name__}: {exc}"
        if self.distributed:
            dist.broadcast_object_list(result, src=dist.get_global_rank(self.dp_group, 0), group=self.dp_group)
            if result[0] is not None:
                raise RuntimeError(f"{description}: {result[0]}")

    def save(self, path):
        rank_states = None
        if self.distributed:
            rank_states = [None] * self.dp_size if self.is_main else None
            dist.gather_object(capture_rng_state(self.device), rank_states,
                               dst=dist.get_global_rank(self.dp_group, 0), group=self.dp_group)
        self.run_on_main(lambda: save_checkpoint(
            path, self.raw_model, self.optimizers, self.global_step, self.config,
            self.dataset_sha256, self.tokenizer_sha256, self.data_schedule,
            self.parallel_topology, rank_states, task_identity=self.task_identity), "SFT checkpoint save")

    def resume(self, path):
        self.global_step = load_checkpoint(
            path, self.raw_model, self.optimizers, self.config, self.dataset_sha256,
            self.tokenizer_sha256, self.data_schedule, self.parallel_topology,
            self.dp_rank, self.device, task_identity=self.task_identity)
        self.train_loader.batch_sampler.start_position = (self.global_step * self.config.gradient_accumulation_steps
                                                          * self.config.micro_batch_size * self.dp_size)
        self.train_iter = None

    def train(self, *, stop_after_step=None, monitor=None):
        end = self.config.max_steps if stop_after_step is None else stop_after_step
        if stop_after_step is not None and (type(end) is not int or not self.global_step < end < self.config.max_steps):
            raise ValueError("Invalid pause step")
        while self.global_step < end:
            if monitor is not None:
                monitor.start_step()
            metrics = self.train_step()
            step = self.global_step
            log = step == 1 or step % self.config.log_interval == 0 or step == end
            if monitor is not None:
                monitor.end_step(metrics, log)
            if self.is_main and log:
                print(f"SFT Step {step}/{self.config.max_steps} | Loss {metrics['train_loss']:.4f} | "
                      f"Supervised tokens {metrics['supervised_tokens']} | LR {metrics['adamw_lr']:.2e}", flush=True)
            if step % self.config.eval_interval == 0 or step == self.config.max_steps:
                def evaluate_main():
                    if self.val_loader is None:
                        return
                    with self._attention_context():
                        result = evaluate(self.raw_model, self.val_loader, self.device,
                                          self.config.eval_batches, self.amp_dtype)
                    if monitor is not None:
                        monitor.evaluation(result)
                    print(f"SFT validation step {step}: {result}", flush=True)
                self.run_on_main(evaluate_main, "SFT evaluation")
            if step % self.config.checkpoint_interval == 0 or step == end:
                path = Path(self.config.checkpoint_dir) / f"checkpoint_step_{step}.pt"
                self.save(path)
                self.run_on_main(lambda: prune_checkpoints(path.parent, self.config.keep_last_n_checkpoints),
                                 "SFT checkpoint retention")
        if monitor is not None:
            monitor.finish()
