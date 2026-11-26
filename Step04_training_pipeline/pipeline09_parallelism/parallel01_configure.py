"""并行拓扑：描述训练资源，不执行模型切分。"""
from dataclasses import dataclass

from Step03_model.model00_configure.model00_config import BaseModelConfig


@dataclass(frozen=True)
class ParallelConfig:
    world_size: int = 1
    tp_size: int = 1
    pp_size: int = 1
    dp_strategy: str = "ddp"

    def __post_init__(self):
        if any(type(size) is not int or size < 1 for size in (self.world_size, self.tp_size, self.pp_size)):
            raise ValueError("Parallel sizes must be positive.")
        if self.world_size % (self.tp_size * self.pp_size):
            raise ValueError("world_size must be divisible by tp_size * pp_size.")
        if self.dp_strategy not in ("ddp", "fsdp2", "zero1", "zero2", "zero3"):
            raise ValueError("Unsupported DP strategy.")
        # DeepSpeed ZeRO-2/3 先按独立数据并行路径规划，不与 PP/TP 混用。
        if self.dp_strategy in ("zero2", "zero3") and self.tp_size * self.pp_size > 1:
            raise ValueError("ZeRO-2/3 currently require tp_size=pp_size=1 in this project.")

    @property
    def dp_size(self) -> int:
        return self.world_size // (self.pp_size * self.tp_size)

    @property
    def mesh_shape(self) -> tuple[int, int, int]:
        return self.dp_size, self.pp_size, self.tp_size

    def coordinates(self, rank: int) -> tuple[int, int, int]:
        """返回全局 Rank 在 (DP, PP, TP) 中的位置。"""
        dp_rank, model_rank = divmod(rank, self.pp_size * self.tp_size)
        pp_rank, tp_rank = divmod(model_rank, self.tp_size)
        return dp_rank, pp_rank, tp_rank

    def accumulation_steps(self, global_batch_size: int, micro_batch_size: int) -> int:
        """只计算数据并行副本；TP/PP 不产生额外独立样本。"""
        local_batch = micro_batch_size * self.dp_size
        if local_batch <= 0 or global_batch_size <= 0 or global_batch_size % local_batch:
            raise ValueError("Global batch must be a positive multiple of micro batch * DP size.")
        return global_batch_size // local_batch

    def validate_model(self, model: BaseModelConfig) -> None:
        """第一版计划采用完整 Head 切分、均匀 FFN/词表切分及等层数 PP。"""
        if any(size % self.tp_size for size in (
            model.n_heads, model.n_kv_heads, model.d_ff, model.vocab_size
        )):
            raise ValueError("Q/KV heads, FFN width and vocab size must be divisible by TP size.")
        if model.n_layers % self.pp_size:
            raise ValueError("Layer count must be divisible by PP size for equal stages.")
