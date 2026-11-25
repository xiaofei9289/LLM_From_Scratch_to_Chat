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
