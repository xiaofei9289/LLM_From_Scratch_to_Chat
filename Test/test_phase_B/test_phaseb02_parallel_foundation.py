import pytest

from Step02_data.data06_data_loader import InfiniteCyclicBatchSampler
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import initialize_parallel


@pytest.mark.parametrize("size", [1, 4, 8])
def test_data_parallel_sampler(size):
    samplers = [iter(InfiniteCyclicBatchSampler(71, 3, rank, size)) for rank in range(size)]
    for step in range(5):
        batches = [index for sampler in samplers for index in next(sampler)]
        assert batches == [(step * 3 * size + offset) % 71 for offset in range(3 * size)]
        assert len(set(batches)) == len(batches)


def test_rank_boundary(monkeypatch):
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="RANK"):
        initialize_parallel("cpu")
