from pathlib import Path

import pytest

from Step02_data.data06_data_loader import InfiniteCyclicBatchSampler
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig
from Experiment_Settings.config_loader.config_loader import build_parallel_config, load_experiment


def test_three_dimensional_coordinates():
    config = ParallelConfig(world_size=8, tp_size=2, pp_size=2)
    assert config.mesh_shape == (2, 2, 2)
    assert [config.coordinates(rank) for rank in range(8)] == [
        (d, p, t) for d in range(2) for p in range(2) for t in range(2)
    ]
    assert config.accumulation_steps(256, 4) == 32


@pytest.mark.parametrize("world_size", [1, 4, 8])
def test_data_parallel_sampler(world_size):
    config = ParallelConfig(world_size=world_size)
    samplers = [InfiniteCyclicBatchSampler(37, 4, rank, config.dp_size)
                for rank in range(config.dp_size)]
    for sampler in samplers:
        sampler.start_position = 32
    iterators = [iter(sampler) for sampler in samplers]
    for step in range(3):
        actual = [sample for it in iterators for sample in next(it)]
        start = 32 + step * 4 * config.dp_size
        assert actual == [(start+i) % 37 for i in range(4*config.dp_size)]


def test_model_parallel_peers_share_samples():
    config = ParallelConfig(world_size=8, tp_size=2, pp_size=2)
    batches = [next(iter(InfiniteCyclicBatchSampler(64, 4, config.coordinates(rank)[0], config.dp_size)))
               for rank in range(8)]
    assert batches[:4] == [[0, 1, 2, 3]] * 4
    assert batches[4:] == [[4, 5, 6, 7]] * 4


def test_gqa_tp_constraints():
    model = BaseModelConfig(vocab_size=65536, n_heads=6, n_kv_heads=3, d_ff=4096)
    with pytest.raises(ValueError, match="Q/KV"):
        ParallelConfig(world_size=8, tp_size=2).validate_model(model)


def test_classic_d20_candidate():
    path = (Path(__file__).resolve().parents[2] / "Experiment_Settings"
            / "pretraining_configures" / "exp003_nanochat_d20_561m.yaml")
    settings = load_experiment(path)
    settings["parallelism"] = {"tp_size": 2, "pp_size": 2, "dp_strategy": "fsdp2"}
    config = build_parallel_config(settings, world_size=8)
    assert config.mesh_shape == (2, 2, 2)
    assert config.accumulation_steps(256, 4) == 32


def test_invalid_batch_and_layout():
    with pytest.raises(ValueError):
        ParallelConfig(world_size=4, tp_size=3)
    with pytest.raises(ValueError):
        ParallelConfig(world_size=8, tp_size=2, pp_size=2, dp_strategy="zero3")
    with pytest.raises(ValueError):
        ParallelConfig(world_size=4).accumulation_steps(127, 4)


def test_config_loader():
    settings = {"model": {"vocab_size": 1024, "n_heads": 4, "n_kv_heads": 2},
                "parallelism": {"tp_size": 2, "pp_size": 2, "dp_strategy": "fsdp2"}}
    config = build_parallel_config(settings, world_size=8)
    assert config.mesh_shape == (2, 2, 2)
    assert config.dp_strategy == "fsdp2"
