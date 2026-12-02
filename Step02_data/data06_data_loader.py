"""PyTorch DataLoader 工厂和项目专用的无限循环训练采样器。"""

import torch
from torch.utils.data import DataLoader, Sampler


def build_dataloader(
    dataset,
    batch_size=8,
    num_workers=0,
    drop_last=False,
    pin_memory=False,
    persistent_workers=False,
    seed=42,
):
    # 独立 Generator：创建迭代器时不改变模型使用的全局 Torch RNG。
    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
        drop_last=drop_last,
        generator=generator,
    )


class InfiniteCyclicBatchSampler(Sampler):
    """按 Dataset 的固定顺序循环读取，每次返回一个完整 Batch。"""

    def __init__(self, num_samples: int, batch_size: int, rank: int = 0, world_size: int = 1):
        if num_samples <= 0 or batch_size <= 0:
            raise ValueError("Training samples and batch size must be positive.")
        if not 0 <= rank < world_size:
            raise ValueError("Invalid data-parallel rank or size.")

        if num_samples < batch_size * world_size:
            raise ValueError("Training requires at least one complete global micro-batch.")

        self.num_samples = num_samples
        self.rank = rank
        self.world_size = world_size
        self.batch_size = batch_size
        self.start_position = 0

    def __iter__(self):
        position = self.start_position
        while True:
            local_start = position + self.rank * self.batch_size
            yield [
                (local_start + i) % self.num_samples
                for i in range(self.batch_size)
            ]
            position += self.batch_size * self.world_size


def build_cyclic_dataloader(dataset, batch_size=8, num_workers=0, seed=42, rank=0, world_size=1,
                            pin_memory=False, persistent_workers=False):
    """按 DDP Rank 分配全局样本序列。"""
    batch_sampler = InfiniteCyclicBatchSampler(len(dataset), batch_size, rank, world_size)
    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
        generator=generator,
    )
