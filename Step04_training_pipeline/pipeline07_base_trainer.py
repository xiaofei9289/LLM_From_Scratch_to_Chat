"""预训练和 SFT 共用一次参数更新与训练循环。"""
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_

from Step02_data.data06_data_loader import InfiniteCyclicBatchSampler

from .pipeline02_loss import compute_loss
from .pipeline04_scheduler import set_learning_rates
from .pipeline05_checkpoint import base_task, capture_rng_state, load_checkpoint, prune_checkpoints, save_checkpoint
from .pipeline06_evaluator import evaluate
from .pipeline09_parallelism.parallel02_runtime import run_on_main


class Trainer:
    def __init__(self, model, train_loader, val_loader, optimizers, config,
                 dataset_sha256=None, tokenizer_sha256=None, *, task_identity=None, formal_identity=None):
        self.model = model
        self.distributed = isinstance(model, DDP)
        self.raw_model = model.module if self.distributed else model
        self.dp_group = model.process_group if self.distributed else None
        if self.distributed and self.dp_group is not dist.group.WORLD:
            raise ValueError("Training uses the default DDP group.")
        self.dp_rank = dist.get_rank() if self.distributed else 0
        self.dp_size = dist.get_world_size() if self.distributed else 1
        self.is_main = self.dp_rank == 0
        self.device = next(model.parameters()).device
        self.amp_dtype = torch.bfloat16 if config.precision == "bf16" else None
        if self.amp_dtype == torch.bfloat16 and self.device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("BF16 requires native CUDA BF16 support.")
        if config.deterministic and (not torch.are_deterministic_algorithms_enabled()
                                     or torch.is_deterministic_algorithms_warn_only_enabled()):
            raise ValueError("Configure deterministic runtime before constructing Trainer.")

        sampler = train_loader.batch_sampler
        if not isinstance(sampler, InfiniteCyclicBatchSampler):
            raise ValueError("Training requires the cyclic batch sampler.")
        if (sampler.batch_size, sampler.rank, sampler.world_size) != (config.micro_batch_size, self.dp_rank, self.dp_size):
            raise ValueError("Training batch sampler does not match the runtime.")
        if config.tokenizer_path is not None and not tokenizer_sha256:
            raise ValueError("缺少训练开始时校验过的 Tokenizer 指纹。")
        self.task_identity = task_identity if task_identity is not None else base_task()
        self.masked = self.task_identity["stage"] in ("mid_training", "sft")
        if self.masked and (set(optimizers) != {"adamw"} or not dataset_sha256 or not tokenizer_sha256):
            raise ValueError("Post-training requires AdamW and verified dataset and Tokenizer identities.")

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.optimizers = optimizers
        self.dataset_sha256 = dataset_sha256
        self.tokenizer_sha256 = tokenizer_sha256
        self.formal_identity = formal_identity
        self.global_step = 0
        self.train_iter = None

    def _get_batch(self):
        if self.train_iter is None:
            self.train_iter = iter(self.train_loader)
        input_ids, labels = next(self.train_iter)
        return input_ids.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)

    def train_step(self):
        masked = self.masked
        started = perf_counter()
        accumulation = self.config.gradient_accumulation_steps
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=self.device, dtype=torch.float64 if masked else torch.float32)
        token_count = torch.zeros((), dtype=torch.int64, device=self.device) if masked else None

        for micro_step in range(accumulation):
            ids, labels = self._get_batch()
            if masked:
                token_count += (labels != -100).sum()
            # DDP 的 no_sync 同时覆盖 Forward 和 Backward。
            sync = self.model.no_sync() if self.distributed and micro_step + 1 < accumulation else nullcontext()
            with sync:
                with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
                    loss = compute_loss(self.model(ids), labels, reduction="sum" if masked else "mean")
                (loss if masked else loss / accumulation).backward()
            total_loss += loss.detach()

        if self.distributed:
            dist.all_reduce(total_loss)
            if masked:
                dist.all_reduce(token_count)

        if masked:
            count = token_count.item()
            if count == 0:
                self.model.zero_grad(set_to_none=True)
                raise ValueError("No supervised tokens in global optimizer step")
            # DDP 已把梯度除以 world_size。改成按全局有效 token 平均。
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(self.dp_size / count)
            denominator = count
        else:
            denominator = accumulation * self.dp_size

        norm = clip_grad_norm_(self.model.parameters(), self.config.grad_clip, error_if_nonfinite=True)
        metrics = {"train_loss": total_loss.item() / denominator, "grad_norm": norm.item()}
        set_learning_rates(self.optimizers, self.config, self.global_step)
        for name, optimizer in self.optimizers.items():
            metrics[f"{name}_lr"] = optimizer.param_groups[0]["lr"]
            optimizer.step()
        self.global_step += 1
        if masked:
            metrics.update(supervised_tokens=count, supervised_tokens_per_s=count / max(perf_counter() - started, 1e-12))
        return metrics

    def run_on_main(self, action, description):
        return run_on_main(action, description, distributed=self.distributed, return_result=False)

    def save_checkpoint(self, path):
        rng = capture_rng_state(self.device)
        states = [rng]
        if self.distributed:
            states = [None] * self.dp_size if self.is_main else None
            dist.gather_object(rng, states, dst=0)
        self.run_on_main(lambda: save_checkpoint(
            path, self.raw_model, self.optimizers, self.global_step, self.config,
            self.dataset_sha256, self.tokenizer_sha256,
            rank_rng_states=states, task_identity=self.task_identity, formal_identity=self.formal_identity,
        ), "Checkpoint save")

    def load_checkpoint(self, path):
        self.global_step = load_checkpoint(
            path, self.raw_model, self.optimizers, self.config, self.dataset_sha256, self.tokenizer_sha256,
            world_size=self.dp_size, dp_rank=self.dp_rank, task_identity=self.task_identity,
            formal_identity=self.formal_identity,
        )
        # 按已完成更新计算位置，忽略 DataLoader 预取进度。
        self.train_loader.batch_sampler.start_position = (
            self.global_step * self.config.gradient_accumulation_steps * self.config.micro_batch_size * self.dp_size
        )
        self.train_iter = None

    def train(self, save_checkpoints=True, monitor=None, stop_after_step=None):
        config = self.config
        end_step = config.max_steps if stop_after_step is None else stop_after_step
        if stop_after_step is not None and (not save_checkpoints or type(end_step) is not int
                                            or not self.global_step < end_step < config.max_steps):
            raise ValueError("Pause requires a checkpoint and start_step < stop_after_step < max_steps.")
        while self.global_step < end_step:
            if monitor is not None:
                monitor.start_step()
            metrics = self.train_step()
            step = self.global_step
            should_log = step == 1 or step % config.log_interval == 0 or step == end_step
            if monitor is not None:
                monitor.end_step(metrics, should_log)
            if self.is_main and should_log:
                print(f"Step {step}/{config.max_steps} | Loss: {metrics['train_loss']:.4f} | "
                      f"Grad Norm: {metrics['grad_norm']:.4f} | AdamW LR: {metrics['adamw_lr']:.2e}")
            if step % config.eval_interval == 0 or step == config.max_steps:
                def validate():
                    if self.val_loader is not None:
                        result = evaluate(self.raw_model, self.val_loader, self.device, config.eval_batches, self.amp_dtype)
                        if monitor is not None:
                            monitor.evaluation(result)
                        print(f"Step {step} | Val Loss: {result['val_loss']:.4f} | PPL: {result['perplexity']:.4f}")
                self.run_on_main(validate, "Validation")
            if save_checkpoints and (step % config.checkpoint_interval == 0 or step == end_step):
                path = Path(config.checkpoint_dir) / f"checkpoint_step_{step}.pt"
                self.save_checkpoint(path)
                if config.keep_last_n_checkpoints is not None:
                    self.run_on_main(lambda: prune_checkpoints(path.parent, config.keep_last_n_checkpoints),
                                     "Checkpoint retention")
        if monitor is not None:
            monitor.finish()
