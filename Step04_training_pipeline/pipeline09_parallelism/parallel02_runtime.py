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


def configure_deterministic_runtime(enabled: bool) -> None:
    """在设备/DDP 初始化前调用；每个训练进程执行相同策略。

    不实现新的计算算法；由 PyTorch 选择确定性实现，不支持时直接报错。
    SDPA 后端仍由原配置决定。正式训练与验收应使用新进程。
    """
    if type(enabled) is not bool:
        raise ValueError("deterministic must be a boolean.")
    if enabled:
        required = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "NVIDIA_TF32_OVERRIDE": "0"}
        if torch.cuda.is_initialized() and any(os.environ.get(k) != v for k, v in required.items()):
            raise RuntimeError("Set deterministic runtime before CUDA initialization; start a new process.")
        os.environ.update(required)
        torch.backends.cudnn.benchmark = False
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(enabled, warn_only=False)


def deterministic_runtime_state() -> dict:
    """实际运行状态，用于 Benchmark、Manifest 和验收证据。"""
    return dict(deterministic=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                matmul_precision=torch.get_float32_matmul_precision(),
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)


def initialize_parallel(config: ParallelConfig, device: str = "auto", *,
                        deterministic: bool = False) -> ParallelRuntime:
    """每进程绑定设备；多进程时创建真实的 PyTorch 通信组。"""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size != config.world_size:
        raise ValueError("Parallel config world_size must match torchrun WORLD_SIZE.")

    configure_deterministic_runtime(deterministic)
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
