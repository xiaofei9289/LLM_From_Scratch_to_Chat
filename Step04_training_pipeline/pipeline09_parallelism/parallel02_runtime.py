"""原生 DDP：每进程绑定设备，仅使用默认通信组。"""
import os
import random
from dataclasses import dataclass

import numpy as np

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

@dataclass(frozen=True)
class ParallelRuntime:
    world_size: int
    rank: int
    device: torch.device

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


def initialize_parallel(device: str = "auto", *, deterministic: bool = False) -> ParallelRuntime:
    """每进程绑定设备；多进程时创建真实的 PyTorch 通信组。"""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not 0 <= rank < world_size or local_rank < 0:
        raise ValueError("Invalid RANK or LOCAL_RANK.")
    configure_deterministic_runtime(deterministic)
    device = get_device(device)
    if device.type == "cuda":
        if world_size > 1 or device.index is None:
            device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)

    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return ParallelRuntime(world_size, rank, device)


def wrap_data_parallel(model, runtime):
    if runtime.world_size == 1:
        return model
    devices = [runtime.device.index] if runtime.device.type == "cuda" else None
    # RoPE 的 buffers 由配置生成，每个 Rank 已具有同样的值。
    return DDP(model, device_ids=devices, forward_sync_buffers=False)


def cleanup_parallel() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_on_main(action, description, *, distributed: bool, return_result=True):
    """All ranks call at the same boundary; rank zero returns a small result or error."""
    if not distributed:
        value = action()
        return value if return_result else None
    result = [None, None]
    if dist.get_rank() == 0:
        try:
            value = action()
            if return_result:
                result[0] = value
        except Exception as exc:
            result[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(result, src=0)
    if result[1] is not None:
        raise RuntimeError(f"{description} failed: {result[1]}")
    return result[0]
