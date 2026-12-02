import torch
from torch import nn

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model01_components.component02_norm import RMSNorm
from Step03_model.model01_components.component03_rope import RotaryPositionalEmbedding
from Step03_model.model01_components.component04_attention import CausalSelfAttention
from Step03_model.model01_components.component05_mlp import ReLUSquaredMLP, SwiGLU
from Step03_model.model01_components.component06_kv_cache import KVCache


class TransformerBlock(nn.Module):
    def __init__(self, config: BaseModelConfig):
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.d_model, config.norm_eps)
        self.mlp = SwiGLU(config) if config.mlp_type == "swiglu" else ReLUSquaredMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryPositionalEmbedding,
        start_pos: int = 0,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), rope, start_pos, kv_cache)
        return x + self.mlp(self.mlp_norm(x))
