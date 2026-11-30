from pathlib import Path
import pytest
from Step02_data.data06_data_loader import InfiniteCyclicBatchSampler
from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import initialize_parallel
from Experiment_Settings.config_loader.config_loader import build_parallel_config, load_experiment, serialize_parallel_config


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


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_world_size(value):
    with pytest.raises(ValueError, match="world_size"):
        ParallelConfig(value)


@pytest.mark.parametrize("parallel", [{"tp_size": 2}, {"pp_size": 2}, {"dp_strategy": "fsdp2"},
                                       {"dp_strategy": "zero3"}, {"tp_size": True}, {"pp_size": 1.0}])
def test_reject_non_ddp(parallel):
    with pytest.raises(ValueError, match="only DDP"):
        build_parallel_config({"parallelism": parallel}, 8)


@pytest.mark.parametrize("name", ["exp001_minimind_104m", "exp002_nanochat_185m", "exp003_nanochat_d20_561m"])
def test_formal_legacy_ddp(name):
    path = Path(__file__).resolve().parents[2] / "Experiment_Settings/pretraining_configures" / (name + ".yaml")
    config = build_parallel_config(load_experiment(path), 8)
    assert config.dp_size == 8
    assert serialize_parallel_config(config) == dict(world_size=8, tp_size=1, pp_size=1, dp_strategy="ddp")


def test_rank_boundary(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "1")
    with pytest.raises(ValueError, match="RANK"):
        initialize_parallel(ParallelConfig(), "cpu")
