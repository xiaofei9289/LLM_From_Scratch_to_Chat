import torch
import torch.nn as nn

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model01_components.component02_norm import RMSNorm
from Step03_model.model01_components.component03_rope import RotaryPositionalEmbedding
from Step03_model.model01_components.component04_attention import CausalSelfAttention
from Step03_model.model01_components.component05_mlp import MLP
from Step03_model.model01_components.component06_kv_cache import KVCache


class TransformerBlock(nn.Module):

    def __init__(self, config: BaseModelConfig):
        super().__init__()

        # 1. Attention normalization
        self.attention_norm = RMSNorm(
            dim=config.d_model,
            eps=config.norm_eps,
        )

        # 2. Causal self-attention
        self.attention = CausalSelfAttention(config)

        # 3. MLP normalization
        self.mlp_norm = RMSNorm(
            dim=config.d_model,
            eps=config.norm_eps,
        )

        # 4. MLP (SwiGLU / ReLU²)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryPositionalEmbedding,
        start_pos: int = 0,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:

        # 1. Attention pre-normalization
        norm_x = self.attention_norm(x)

        # 2. Causal self-attention
        attention_output = self.attention(
            norm_x,
            rope=rope,
            start_pos=start_pos,
            kv_cache=kv_cache,
        )

        # 3. Attention residual connection
        x = x + attention_output

        # 4. MLP pre-normalization
        norm_x = self.mlp_norm(x)

        # 5. MLP
        mlp_output = self.mlp(norm_x)

        # 6. MLP residual connection
        x = x + mlp_output

        return x
