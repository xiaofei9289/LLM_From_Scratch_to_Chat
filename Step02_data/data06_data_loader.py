import torch
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler


def build_dataloader(
    dataset,
    batch_size=8,
    num_workers=0,
    rank=0,
    world_size=1,
    drop_last=False,
    pin_memory=False,
    persistent_workers=False,
):
    # 多 GPU 才需要 DistributedSampler
    sampler = None

    if world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=drop_last,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
        drop_last=drop_last,
    )


class InfiniteCyclicBatchSampler(Sampler):
    """按 Dataset 的固定顺序循环读取，每次返回一个完整 Batch。"""

    def __init__(self, num_samples: int, batch_size: int, rank: int = 0, world_size: int = 1):
        if num_samples <= 0 or batch_size <= 0:
            raise ValueError("Training samples and batch size must be positive.")

        if not 0 <= rank < world_size:
            raise ValueError("Invalid data-parallel rank or size.")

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
    """按 DP Rank 分配全局样本序列；TP/PP 同组应使用相同 DP Rank。"""
    batch_sampler = InfiniteCyclicBatchSampler(len(dataset), batch_size, rank, world_size)

    # DataLoader 创建迭代器时会生成 Worker Seed。
    # 使用独立 Generator，避免恢复迭代器时改变模型的随机状态。
    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
        generator=generator,
    )
