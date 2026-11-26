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

    return settings


def build_model_config(settings: dict) -> BaseModelConfig:
    """复用 Step03 的配置类及其参数校验。"""
    return BaseModelConfig(**settings["model"])


def build_parallel_config(settings: dict, world_size: int = 1):
    """读取并行拓扑；GPU 总数由启动环境传入，而不是写死在 YAML。"""
    from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig

    config = ParallelConfig(world_size=world_size, **settings.get("parallelism", {}))
    config.validate_model(build_model_config(settings))
    return config


def build_training_config(settings: dict, **overrides):
    """未确定的正式步数不得静默使用默认值。"""
    from Step04_training_pipeline.pipeline01_configure import TrainingConfig

    values = {**settings["training"], **overrides}
    if values.get("max_steps") is None or values.get("warmup_steps") is None:
        raise ValueError("Set max_steps and warmup_steps before training.")
    if "betas" in values:
        values["betas"] = tuple(values["betas"])
    return TrainingConfig(**values)
