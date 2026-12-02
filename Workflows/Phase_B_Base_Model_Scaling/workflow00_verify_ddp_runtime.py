"""Verify default DDP process group and rank-local data allocation."""
import argparse

import torch
import torch.distributed as dist

from Step02_data.data06_data_loader import InfiniteCyclicBatchSampler
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import initialize_parallel, cleanup_parallel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    runtime = initialize_parallel(args.device)
    try:
        sampler = InfiniteCyclicBatchSampler(64, 4, runtime.rank, runtime.world_size)
        batch = next(iter(sampler))
        assert batch == [(runtime.rank * 4 + i) % 64 for i in range(4)]
        if runtime.world_size > 1:
            assert dist.get_rank() == runtime.rank and dist.get_world_size() == runtime.world_size
            value = torch.tensor([runtime.rank], device=runtime.device)
            gathered = [torch.empty_like(value) for _ in range(runtime.world_size)]
            dist.all_gather(gathered, value)
            assert [int(t.item()) for t in gathered] == list(range(runtime.world_size))
        print(f"DDP_RUNTIME_PASS rank={runtime.rank}, world_size={runtime.world_size}, samples={batch}", flush=True)
    finally:
        cleanup_parallel()


if __name__ == "__main__":
    main()
