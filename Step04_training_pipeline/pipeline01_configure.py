from dataclasses import dataclass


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

    # 6. Evaluation
    eval_interval: int = 500
    eval_batches: int = 50

    # 7. Checkpoint
    checkpoint_interval: int = 1000
    checkpoint_dir: str = "outputs/checkpoints"
    tokenizer_path: str | None = "outputs/tokenizer.json"  # 用于保存 Tokenizer 指纹

    # 8. Logging
    log_interval: int = 10

    def __post_init__(self):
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

        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError("Invalid warmup_steps.")

        if not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("Invalid min_lr_ratio.")

        if self.precision != "fp32":
            raise ValueError("Training currently supports FP32 only.")
