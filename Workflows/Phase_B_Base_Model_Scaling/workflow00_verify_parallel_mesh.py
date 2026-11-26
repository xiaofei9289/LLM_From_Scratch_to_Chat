"""验证 DeviceMesh 与 DP 数据分配；不执行模型分布式训练。"""
import argparse
import os

import torch
import torch.distributed as dist

from Step02_data.data06_data_loader import InfiniteCyclicBatchSampler
from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import initialize_parallel, cleanup_parallel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--pp-size", type=int, default=1)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = ParallelConfig(
        world_size=int(os.environ.get("WORLD_SIZE", "1")),
        tp_size=args.tp_size, pp_size=args.pp_size,
    )
    runtime = initialize_parallel(config, args.device)
    try:
        coords = config.coordinates(runtime.rank)
        sampler = InfiniteCyclicBatchSampler(64, 4, runtime.dp_rank, config.dp_size)
        batch = next(iter(sampler))
        if runtime.mesh is not None:
            assert tuple(runtime.mesh.get_coordinate()) == coords
            value = torch.tensor([runtime.rank], device=runtime.device)
            for axis in ("dp", "pp", "tp"):
                group = runtime.mesh[axis].get_group()
                gathered = [torch.empty_like(value) for _ in range(dist.get_world_size(group))]
                dist.all_gather(gathered, value, group=group)
                members = [int(t.item()) for t in gathered]
                axis_index = ("dp", "pp", "tp").index(axis)
                expected = [rank for rank in range(config.world_size)
                            if all(config.coordinates(rank)[i] == coords[i]
                                   for i in range(3) if i != axis_index)]
                assert members == expected
        print(f"Rank {runtime.rank}: DP/PP/TP={coords}, samples={batch}", flush=True)
    finally:
        cleanup_parallel()


if __name__ == "__main__":
    main()
