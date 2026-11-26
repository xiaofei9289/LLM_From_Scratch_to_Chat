"""使用 PyTorch 原生 DeviceMesh 组织 DP、PP、TP 通信组。"""
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from .parallel01_configure import ParallelConfig


@dataclass
class ParallelRuntime:
    config: ParallelConfig
    rank: int
    device: torch.device
    mesh: DeviceMesh | None

    @property
    def dp_rank(self) -> int:
        return self.config.coordinates(self.rank)[0]

    @property
    def pp_rank(self) -> int:
        return self.config.coordinates(self.rank)[1]

    @property
    def tp_rank(self) -> int:
        return self.config.coordinates(self.rank)[2]

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def get_device(device: str) -> torch.device:
    """选择训练设备。"""

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return torch.device(device)


def initialize_parallel(config: ParallelConfig, device: str = "auto") -> ParallelRuntime:
    """每进程绑定设备；多进程时创建真实的 PyTorch 通信组。"""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size != config.world_size:
        raise ValueError("Parallel config world_size must match torchrun WORLD_SIZE.")

    device = get_device(device)
    if device.type == "cuda":
        if world_size > 1 or device.index is None:
            device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)

    mesh = None
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        mesh = init_device_mesh(
            device.type, config.mesh_shape, mesh_dim_names=("dp", "pp", "tp")
        )
    return ParallelRuntime(config, rank, device, mesh)


def cleanup_parallel() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()
