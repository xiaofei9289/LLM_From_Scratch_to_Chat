"""读取 YAML 实验配置，并转换为已有的 Config 对象。"""

from pathlib import Path

import yaml

from Step03_model.model00_configure.model00_config import BaseModelConfig


def load_experiment(path: str | Path) -> dict:
    """读取实验 YAML，返回 Python 字典。"""
    with Path(path).open(encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    if not isinstance(settings, dict):
        raise ValueError("Experiment YAML must contain a mapping.")

    # Preserve frozen YAML bytes; only the legacy disabled flag is accepted.
    preparation = settings.get("preparation")
    source = preparation.get("source") if isinstance(preparation, dict) else None
    if isinstance(source, dict) and "use_manifest" in source:
        if source.pop("use_manifest") is not False:
            raise ValueError("preparation.source.use_manifest must be false; manifest source selection is unsupported.")

    return settings


def build_model_config(settings: dict) -> BaseModelConfig:
    """复用 Step03 的配置类及其参数校验。"""
    return BaseModelConfig(**settings["model"])


def build_parallel_config(settings: dict, world_size: int = 1):
    """读取并行拓扑；GPU 总数由启动环境传入，而不是写死在 YAML。"""
    from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig

    legacy = settings.get("parallelism", {})
    if not isinstance(legacy, dict) or set(legacy) - {"dp_strategy", "tp_size", "pp_size"}:
        raise ValueError("Invalid parallelism configuration.")
    if (legacy.get("dp_strategy", "ddp") != "ddp"
            or any(type(legacy.get(name, 1)) is not int or legacy.get(name, 1) != 1
                   for name in ("tp_size", "pp_size"))):
        raise ValueError("Training supports only DDP with TP=PP=1.")
    return ParallelConfig(world_size=world_size)


def serialize_parallel_config(config):
    """Keep historical resolved_config.yaml wire format; not runtime planning."""
    return dict(world_size=config.world_size, tp_size=1, pp_size=1, dp_strategy="ddp")


def build_training_config(settings: dict, **overrides):
    """未确定的正式步数不得静默使用默认值。"""
    from Step04_training_pipeline.pipeline01_configure import TrainingConfig

    values = {**settings["training"], **overrides}
    if values.get("max_steps") is None or values.get("warmup_steps") is None:
        raise ValueError("Set max_steps and warmup_steps before training.")
    if "betas" in values:
        values["betas"] = tuple(values["betas"])
    return TrainingConfig(**values)


def resolve_training_config(settings: dict, world_size: int, *, mode: str,
                            pilot_steps: int | None = None,
                            pilot_warmup: int = 0, **overrides):
    """实验入口：正式预算以 tokens 为准；Pilot 以显式更新步数为准。"""
    model = build_model_config(settings)
    parallel = build_parallel_config(settings, world_size)
    values = {**settings['training'], **overrides}
    for name in ('micro_batch_size', 'gradient_accumulation_steps'):
        if type(values[name]) is not int or values[name] <= 0:
            raise ValueError(f'{name} must be a positive integer.')
    batch = values['micro_batch_size'] * values['gradient_accumulation_steps'] * parallel.dp_size
    tokens_per_step = batch * model.context_length
    if tokens_per_step <= 0:
        raise ValueError('Global batch and tokens_per_step must be positive.')
    budget = settings.get('budget', {})
    target = None
    if mode == 'pilot':
        if type(pilot_steps) is not int or pilot_steps <= 0:
            raise ValueError('Pilot requires explicit positive --pilot-steps.')
        steps, warmup = pilot_steps, pilot_warmup
    elif mode == 'formal':
        if pilot_steps is not None or pilot_warmup:
            raise ValueError('Pilot step overrides are not allowed in formal mode.')
        if type(budget.get('world_size')) is not int or world_size != budget.get('world_size'):
            raise ValueError('Formal world_size must match budget.world_size; use pilot for local tests.')
        target = budget.get('target_tokens')
        if type(target) is not int or target <= 0:
            raise ValueError('Set a positive integer budget.target_tokens before formal training.')
        if values.get('max_steps') is not None or values.get('warmup_steps') is not None:
            raise ValueError('Formal budget is authoritative; set training.max_steps/warmup_steps to null.')
        ratio = budget.get('warmup_ratio')
        if type(ratio) not in (int, float) or not 0 <= ratio < 1:
            raise ValueError('Set budget.warmup_ratio in [0, 1).')
        steps = (target + tokens_per_step - 1) // tokens_per_step
        warmup = int(steps * ratio)
    else:
        raise ValueError('mode must be pilot or formal.')
    config = build_training_config(settings, **{**values, 'max_steps': steps, 'warmup_steps': warmup})
    plan = dict(global_batch_size=batch, tokens_per_step=tokens_per_step,
                target_tokens=target, planned_tokens=steps * tokens_per_step,
                max_steps=steps, warmup_steps=warmup)
    return model, config, parallel, plan
