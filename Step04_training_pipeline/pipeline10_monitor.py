"""轻量训练监控：复用 Trainer 指标、PyTorch 显存 API 和标准库 CSV。"""
import csv
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from .pipeline05_checkpoint import capture_rng_state, restore_rng_state


class TrainingMonitor:
    FIELDS = (
        "step", "event", "session_start_step", "tokens_seen", "train_loss", "grad_norm", "adamw_lr",
        "muon_lr", "val_loss", "perplexity", "window_steps", "step_time_s",
        "tokens_per_s", "peak_allocated_bytes", "peak_reserved_bytes",
        "session_train_s", "session_wall_s",
    )

    def __init__(self, trainer, path, *, resume=False):
        if not trainer.cyclic:
            raise ValueError("训练监控的 Token 计数要求固定长度循环 Batch。")
        self.trainer = trainer
        self.path = Path(path)
        self.tokens_per_step = (trainer.config.micro_batch_size
                                * trainer.config.gradient_accumulation_steps
                                * trainer.raw_model.config.context_length * trainer.dp_size)
        self.resume = resume
        self.session_start_step = trainer.global_step
        self.file = None
        self.run = None
        self.window_steps = 0
        self.window_s = 0.0
        self.session_train_s = 0.0

    @contextmanager
    def _preserve_rng(self):
        # 可选第三方日志工具不应改变训练随机数序列。
        state = capture_rng_state(self.trainer.device)
        try:
            yield
        finally:
            restore_rng_state(state, self.trainer.device)

    def _open(self):
        if self.trainer.config.log_csv:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                if not self.resume:
                    raise FileExistsError(f"日志已存在：{self.path}，请使用新输出目录或恢复训练。")
                # 旧 checkpoint 之后的记录属于被放弃的训练分支，原子重写。
                with self.path.open(newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    if reader.fieldnames != list(self.FIELDS):
                        raise ValueError("训练日志 CSV 格式不一致。")
                    rows = [row for row in reader if int(row["step"]) <= self.trainer.global_step]
                temp = self.path.with_suffix(self.path.suffix + ".tmp")
                with temp.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=self.FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
                temp.replace(self.path)
            self.file = self.path.open("a", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.file, fieldnames=self.FIELDS)
            if self.file.tell() == 0:
                self.writer.writeheader()
                self.file.flush()
        if self.trainer.config.wandb_project:
            with self._preserve_rng():
                import wandb
                # 每次恢复创建独立 session；CSV 是可回滚的完整本地历史。
                self.run = wandb.init(project=self.trainer.config.wandb_project,
                                      config={"training": asdict(self.trainer.config),
                                              "model": asdict(self.trainer.raw_model.config),
                                              "start_step": self.trainer.global_step,
                                              "dp_size": self.trainer.dp_size})
                self.run.define_metric("global_step")
                self.run.define_metric("*", step_metric="global_step")

    def __enter__(self):
        def open_main():
            try:
                self._open()
            except Exception as exc:
                try:
                    self._close(*sys.exc_info())
                except Exception as close_error:
                    exc.add_note(f"Monitoring cleanup also failed: {close_error}")
                raise
        self.trainer.run_on_main(open_main, "Monitoring initialization")
        if self.trainer.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.trainer.device)
        self.started = perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        # 异常退出时不再发起 collective，避免部分 Rank 已退出造成死锁。
        if exc_type is None:
            self.trainer.run_on_main(lambda: self._close(exc_type, exc, tb), "Monitoring close")
        elif self.trainer.is_main:
            try:
                self._close(exc_type, exc, tb)
            except Exception as close_error:
                exc.add_note(f"Monitoring cleanup also failed: {close_error}")

    def _close(self, exc_type, exc, tb):
        try:
            if self.run is not None:
                with self._preserve_rng():
                    self.run.finish(exit_code=int(exc_type is not None))
        finally:
            if self.file is not None:
                self.file.close()

    def start_step(self):
        self.step_started = perf_counter()

    def end_step(self, metrics, log):
        # train_step 已经通过 .item() 读取同步后的指标；只在记录窗口末尾
        # 显式同步设备，避免逐 micro-batch 添加同步。
        device = self.trainer.device
        if log and device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = perf_counter() - self.step_started
        self.window_steps += 1
        self.window_s += elapsed
        self.session_train_s += elapsed
        if not log:
            return
        seconds, train_s, wall_s, allocated, reserved = self._stats()
        self.trainer.run_on_main(lambda: self._write("train", {**metrics, "window_steps": self.window_steps,
                                  "step_time_s": seconds / self.window_steps,
                                  "tokens_per_s": self.tokens_per_step * self.window_steps / max(seconds, 1e-12),
                                  "peak_allocated_bytes": int(allocated) if device.type == "cuda" else None,
                                  "peak_reserved_bytes": int(reserved) if device.type == "cuda" else None,
                                  "session_train_s": train_s, "session_wall_s": wall_s}), "Training logging")
        self.window_steps = 0
        self.window_s = 0.0

    def finish(self):
        # 最终保存完成后统计会话耗时；不把历史 checkpoint 前的时间算进来。
        if self.session_train_s == 0:
            return
        device = self.trainer.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        _, train_s, wall_s, allocated, reserved = self._stats()
        self.trainer.run_on_main(lambda: self._write("summary", {"session_train_s": train_s, "session_wall_s": wall_s,
                                    "peak_allocated_bytes": int(allocated) if device.type == "cuda" else None,
                                    "peak_reserved_bytes": int(reserved) if device.type == "cuda" else None}), "Summary logging")

    def _stats(self):
        device = self.trainer.device
        values = [self.window_s, self.session_train_s, perf_counter() - self.started,
                  torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                  torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0]
        if self.trainer.distributed:
            tensor = torch.tensor(values, dtype=torch.float64, device=device)
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=self.trainer.dp_group)
            values = tensor.tolist()
        return values

    def evaluation(self, metrics):
        if self.trainer.is_main:
            self._write("eval", metrics)

    def _write(self, event, metrics):
        step = self.trainer.global_step
        row = {"step": step, "event": event, "session_start_step": self.session_start_step,
               "tokens_seen": step * self.tokens_per_step, **metrics}
        if self.file is not None:
            self.writer.writerow(row)
            self.file.flush()
        if self.run is not None:
            with self._preserve_rng():
                self.run.log({"global_step": step, "tokens_seen": row["tokens_seen"],
                              **{key: value for key, value in metrics.items() if value is not None}})
