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
        pin_memory=False,
        drop_last=drop_last,
    )


class InfiniteCyclicBatchSampler(Sampler):
    """按 Dataset 的固定顺序循环读取，每次返回一个完整 Batch。"""

    def __init__(self, num_samples: int, batch_size: int):
        if num_samples <= 0 or batch_size <= 0:
            raise ValueError("Training samples and batch size must be positive.")

        self.num_samples = num_samples
        self.batch_size = batch_size
        self.start_position = 0

    def __iter__(self):
        position = self.start_position

        while True:
            yield [
                (position + i) % self.num_samples
                for i in range(self.batch_size)
            ]
            position += self.batch_size


def build_cyclic_dataloader(dataset, batch_size=8, num_workers=0, seed=42):
    """单设备训练专用；验证集仍使用普通有限 DataLoader。"""
    batch_sampler = InfiniteCyclicBatchSampler(len(dataset), batch_size)

    # DataLoader 创建迭代器时会生成 Worker Seed。
    # 使用独立 Generator，避免恢复迭代器时改变模型的随机状态。
    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=False,
        generator=generator,
    )
