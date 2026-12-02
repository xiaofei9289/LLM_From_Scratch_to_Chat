
import math

from .pipeline01_configure import TrainingConfig


def get_lr_multiplier(
    step: int,
    config: TrainingConfig,
) -> float:
    """计算 Linear Warmup + Cosine Decay 学习率乘数。"""

    if type(step) is not int or step < 0:
        raise ValueError("step must be a nonnegative integer.")

    # global_step 从 0 开始，实际更新次数从 1 开始
    step = min(step + 1, config.max_steps)

    # 1. Linear Warmup
    if step <= config.warmup_steps:
        return step / config.warmup_steps

    # 不使用 Warmup 时，第一次更新使用峰值 LR
    decay_start = max(config.warmup_steps, 1)

    if step <= decay_start:
        return 1.0

    # 2. Cosine Decay
    progress = (
        (step - decay_start)
        / (config.max_steps - decay_start)
    )

    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

    return (
        config.min_lr_ratio
        + (1.0 - config.min_lr_ratio) * cosine
    )


def set_learning_rates(optimizers, config, step):
    """Set the rate for the update after the last completed step."""
    multiplier = get_lr_multiplier(step, config)
    base_rates = {"adamw": config.learning_rate, "muon": config.muon_learning_rate}
    for name, optimizer in optimizers.items():
        for group in optimizer.param_groups:
            group["lr"] = base_rates[name] * multiplier
