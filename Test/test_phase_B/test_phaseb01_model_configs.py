"""B05 YAML 候选模型配置验收，无需正式语料或 GPU。"""

from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from Experiment_Settings.config_loader.config_loader import (
    build_model_config,
    load_experiment,
)
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT


CONFIG_DIR = (
    Path(__file__).resolve().parents[2]
    / "Experiment_Settings"
    / "pretraining_configures"
)


@pytest.mark.parametrize(
    "name, dimensions, expected_parameters",
    [
        ("exp001_minimind_104m", (6400, 512, 768, 16, 8, 2, 2048), 104_030_976),
        ("exp002_nanochat_185m", (65536, 2048, 768, 12, 6, 3, 4096), 184_830_720),
        ("exp003_nanochat_d20_561m", (65536, 2048, 1280, 20, 10, 2, 5184), 560_712_960),
    ],
    ids=["EXP001", "EXP002", "EXP003"],
)
def test_model_config(name, dimensions, expected_parameters):
    # 使用正式 YAML 和实际 Loader，而不是测试中自行创建模型配置。
    settings = load_experiment(CONFIG_DIR / f"{name}.yaml")
    assert settings["experiment_name"] == name
    config = build_model_config(settings)

    assert (
        config.vocab_size, config.context_length, config.d_model,
        config.n_layers, config.n_heads, config.n_kv_heads, config.d_ff,
    ) == dimensions
    assert config.mlp_type == "swiglu"
    assert config.tie_weights is True
    assert config.qk_norm_scale == 1.0
    assert config.norm_eps == 1e-5
    assert config.rope_theta == 10000.0
    assert config.use_residual_scaling is False
    assert config.use_embedding_residual is False

    # 每次构建独立对象；可通过 Checkpoint 使用的字段字典恢复。
    assert build_model_config(settings) is not config
    assert BaseModelConfig(**asdict(config)) == config

    # Meta Device 仅验证结构和张量形状，不分配真实模型权重。
    with torch.device("meta"):
        model = GPT(config)
        input_ids = torch.empty((1, config.context_length), dtype=torch.long)
        logits = model(input_ids)

    assert len(model.blocks) == config.n_layers
    assert model.lm_head.weight is model.embedding.embedding.weight
    assert logits.shape == (1, config.context_length, config.vocab_size)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected_parameters


def test_load_experiment_requires_mapping(tmp_path):
    # Loader 应拒绝不是字典的 YAML。
    path = tmp_path / "invalid.yaml"
    path.write_text("- invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_experiment(path)


@pytest.mark.parametrize('name, target, steps, warmup', [
    ('exp001_minimind_104m', None, None, None),
    ('exp002_nanochat_185m', 3_711_959_040, 7080, 354),
    ('exp003_nanochat_d20_561m', 11_219_763_200, 21400, 1070),
])
def test_candidate_budget(name, target, steps, warmup):
    from Experiment_Settings.config_loader.config_loader import resolve_training_config
    settings = load_experiment(CONFIG_DIR / f'{name}.yaml')
    assert settings['budget']['target_tokens'] == target
    if target is None:
        with pytest.raises(ValueError, match='target_tokens'):
            resolve_training_config(settings, 4, mode='formal')
    else:
        _, config, _, plan = resolve_training_config(settings, 4, mode='formal')
        assert (config.max_steps, config.warmup_steps) == (steps, warmup)
        assert plan['planned_tokens'] == target
    with pytest.raises(ValueError, match='world_size'):
        resolve_training_config(settings, 1, mode='formal')
    model, config, parallel, plan = resolve_training_config(settings, 1, mode='pilot', pilot_steps=3)
    assert (config.max_steps, config.warmup_steps, parallel.dp_size) == (3, 0, 1)
    assert plan['planned_tokens'] == 3 * config.micro_batch_size * config.gradient_accumulation_steps * model.context_length


@pytest.mark.parametrize("eid", ["exp001", "exp002", "exp003"])
def test_frozen_pretraining_template_identity(eid):
    from Evaluation.experiments import profile, ROOT
    from Step00_corpus.corpus00_config import SourceConfig

    p = profile(eid)  # Strict raw-byte SHA256 and model identity check.
    path = ROOT / p["pretraining_config"]
    before = path.read_bytes()
    source = load_experiment(path)["preparation"]["source"]
    assert "use_manifest" not in source
    SourceConfig(**source)
    assert path.read_bytes() == before


@pytest.mark.parametrize("flag", [False, True, None, 0, "false"])
def test_legacy_source_flag(tmp_path, flag):
    import yaml
    from Step00_corpus.corpus00_config import SourceConfig

    path = tmp_path / "legacy.yaml"
    expected = {"preparation": {"source": {"train_source": "explicit.jsonl"}}}
    path.write_text(yaml.safe_dump(expected), encoding="utf-8")
    assert load_experiment(path) == expected  # New config without legacy flag.
    raw = {"preparation": {"source": {"train_source": "explicit.jsonl", "use_manifest": flag}}}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    before = path.read_bytes()
    if flag is False:
        assert load_experiment(path) == expected
        assert SourceConfig(**load_experiment(path)["preparation"]["source"]).train_source == "explicit.jsonl"
    else:
        with pytest.raises(ValueError, match="use_manifest must be false"):
            load_experiment(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("workflow", ["prepare", "benchmark"])
def test_legacy_flag_reaches_data_preparation(tmp_path, workflow):
    import yaml
    from types import SimpleNamespace

    settings = load_experiment(CONFIG_DIR / "local_pilot_tiny.yaml")
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    train.write_text('{"text":"same training document"}\n', encoding="utf-8")
    val.write_bytes(train.read_bytes())
    settings["preparation"]["source"].update(
        train_source=str(train), val_source=str(val) if workflow == "prepare" else None,
        use_manifest=False,
    )
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    before = path.read_bytes()
    if workflow == "prepare":
        from Workflows.Phase_B_Base_Model_Scaling.workflow05_prepare_experiment_data import prepare_experiment_data
        with pytest.raises(ValueError, match="Exact train/validation"):
            prepare_experiment_data(path, tmp_path / "prepared")
        assert not (tmp_path / "prepared" / "_SUCCESS").exists()
    else:
        from Workflows.Phase_B_Base_Model_Scaling.workflow09_benchmark_data_preparation import run_worker
        with pytest.raises(ValueError, match="Benchmark requires explicit unlimited"):
            run_worker(SimpleNamespace(config=path))
    assert path.read_bytes() == before
