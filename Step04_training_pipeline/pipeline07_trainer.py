"""Pretraining: fixed-length next-token mean; common infrastructure in BaseTrainer."""
import torch
import torch.distributed as dist

from .pipeline02_loss import compute_loss
from .pipeline07_base_trainer import BaseTrainer


class Trainer(BaseTrainer):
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
        for micro_step in range(accumulation_steps):

            input_ids, labels = self._get_batch()

            # 前 A-1 次只在本地累积；最后一次由 DDP 同步梯度。
            # no_sync 必须同时覆盖 Forward 和 Backward。
            sync_context = self._sync_context(micro_step, accumulation_steps)
            with sync_context:
                with self._attention_context(), torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_dtype is not None,
                ):
                    logits = self.model(input_ids)
                    loss = compute_loss(logits, labels)
                (loss / accumulation_steps).backward()

            total_loss += loss.detach()

        grad_norm = self._optimizer_step()

        # 7. Training Metrics：固定长度、无 padding 的训练样本等权平均。
        if self.distributed:
            dist.all_reduce(total_loss, group=self.dp_group)
            total_loss.div_(dist.get_world_size(self.dp_group))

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


    def _print_training(self, step, metrics):
        print(f"Step {step}/{self.config.max_steps} | Loss: {metrics['train_loss']:.4f} | "
              f"Grad Norm: {metrics['grad_norm']:.4f} | AdamW LR: {metrics['adamw_lr']:.2e} | "
              f"Muon LR: {metrics['muon_lr']:.2e}")

    def _print_validation(self, step, metrics):
        print(f"Step {step} | Val Loss: {metrics['val_loss']:.4f} | PPL: {metrics['perplexity']:.4f}")

    def train(self, save_checkpoints=True, monitor=None, stop_after_step=None):
        self._train_loop(save_checkpoints=save_checkpoints, monitor=monitor, stop_after_step=stop_after_step)
        if self.is_main:
            end_step = self.config.max_steps if stop_after_step is None else stop_after_step
            print("Training completed." if end_step == self.config.max_steps else f"Training paused at step {end_step}.")
