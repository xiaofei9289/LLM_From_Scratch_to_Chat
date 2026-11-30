"""数据并行：当前只调用 PyTorch 原生 DDP。"""
import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
from torch.nn.parallel import DistributedDataParallel as DDP

from .parallel02_runtime import ParallelRuntime


def wrap_data_parallel(model, runtime: ParallelRuntime, *, gradient_as_bucket_view=False, gradient_communication="fp32"):
    """单设备保持原模型；多设备使用 DP 通信组。"""
    if type(gradient_as_bucket_view) is not bool:
        raise ValueError("gradient_as_bucket_view must be boolean.")
    if gradient_communication not in ("fp32", "bf16"):
        raise ValueError("Invalid gradient_communication.")
    if gradient_communication == "bf16":
        if runtime.config.dp_size == 1 or runtime.device.type != "cuda":
            raise ValueError("BF16 gradient communication requires multi-GPU CUDA/NCCL.")
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("BF16 gradient communication requires native CUDA BF16 support.")
    if runtime.config.dp_size == 1:
        return model

    group = dist.group.WORLD
    wrapped = DDP(
        model,
        device_ids=[runtime.device.index] if runtime.device.type == "cuda" else None,
        # GPT 的 RoPE Buffer 是确定性的，不需要每次 Forward 广播。
        broadcast_buffers=False,
        gradient_as_bucket_view=gradient_as_bucket_view,
    )
    if gradient_communication == "bf16":
        wrapped.register_comm_hook(group, bf16_compress_hook)
    return wrapped
