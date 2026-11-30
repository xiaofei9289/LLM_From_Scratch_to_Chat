from dataclasses import dataclass
import math


@dataclass
class TrainingConfig:

    # 1. Batch
    micro_batch_size: int = 8
    gradient_accumulation_steps: int = 4

    # 2. Training
    max_steps: int = 10_000
    grad_clip: float = 1.0

    # 3. Optimizer
    learning_rate: float = 3e-4
    muon_learning_rate: float = 3e-4
    muon_momentum: float = 0.95

    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)

    # 4. Scheduler
    warmup_steps: int = 500
    min_lr_ratio: float = 0.1

    # 5. Runtime
    device: str = "auto"
    precision: str = "fp32"
    seed: int = 42
    deterministic: bool = False  # 显式开启确定性运行时；默认保持原训练路径

    # 5.1 Performance：默认保留 Phase A 路径，逐项启用并验证。
    compile_model: bool = False
    native_gqa: bool = False
    flash_attention: bool = False
    bf16_residual: bool = False
    fused_adamw: bool = False
    gradient_as_bucket_view: bool = False
    gradient_communication: str = "fp32"
    pin_memory: bool = False
    persistent_workers: bool = False

    # 6. Evaluation
    eval_interval: int = 500
    eval_batches: int = 50
    eval_batch_size: int | None = None  # None 保持原来的训练 micro batch 大小

    # 7. Checkpoint
    checkpoint_interval: int = 1000
    keep_last_n_checkpoints: int | None = None  # None 保留全部；正式实验建议 3
    checkpoint_dir: str = "outputs/checkpoints"
    tokenizer_path: str | None = "outputs/tokenizer.json"  # 用于保存 Tokenizer 指纹

    # 8. Logging
    log_interval: int = 10
    log_csv: bool = True  # 正式 pretraining 默认记录 CSV
    wandb_project: str | None = None  # 可选；不安装或不配置则不导入 WandB

    def __post_init__(self):
        for name in ("deterministic", "compile_model", "native_gqa", "flash_attention",
                     "bf16_residual", "fused_adamw", "gradient_as_bucket_view",
                     "pin_memory", "persistent_workers", "log_csv"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean.")
        for name in ("grad_clip", "learning_rate", "muon_learning_rate", "muon_momentum",
                     "weight_decay", "min_lr_ratio"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number.")
        if self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive.")
        if not 0 <= self.muon_momentum < 1:
            raise ValueError("muon_momentum must be in [0, 1).")
        if (not isinstance(self.betas, (tuple, list)) or len(self.betas) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v < 1
                       for v in self.betas)):
            raise ValueError("betas must contain two finite numbers in [0, 1).")
        for name in ("micro_batch_size", "gradient_accumulation_steps", "max_steps",
                     "eval_interval", "eval_batches", "checkpoint_interval", "log_interval", "warmup_steps", "seed"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer.")
        for name in ("eval_batch_size", "keep_last_n_checkpoints"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None.")

        if min(
            self.micro_batch_size,
            self.gradient_accumulation_steps,
            self.max_steps,
            self.eval_interval,
            self.eval_batches,
            self.checkpoint_interval,
            self.log_interval,
            self.grad_clip,
        ) <= 0:
            raise ValueError("Training steps, intervals and grad_clip must be positive.")

        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32).")
        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError("Invalid warmup_steps.")

        if not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("Invalid min_lr_ratio.")

        if self.precision not in ("fp32", "bf16"):
            raise ValueError("Training supports fp32 and bf16 only.")
        if self.gradient_communication not in ("fp32", "bf16"):
            raise ValueError("Gradient communication supports fp32 and bf16 only.")
        if self.precision != "bf16" and (self.flash_attention or self.bf16_residual):
            raise ValueError("flash_attention and bf16_residual require bf16 precision.")
