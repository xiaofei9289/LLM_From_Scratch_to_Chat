import torch
from torch import nn
from torch.nn import functional as F

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model01_components.component02_norm import RMSNorm
from Step03_model.model01_components.component03_rope import RotaryPositionalEmbedding
from Step03_model.model01_components.component06_kv_cache import KVCache


class CausalSelfAttention(nn.Module):
    def __init__(self, config: BaseModelConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.n_rep = config.n_heads // config.n_kv_heads
        self.qk_norm_scale = config.qk_norm_scale
        kv_dim = config.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.norm_eps, affine=False)
        self.k_norm = RMSNorm(self.head_dim, config.norm_eps, affine=False)

    def _project_qkv(self, x):
        # [B, T, H*D] -> [B, H, T, D]。K/V 可使用比 Q 更少的头。
        q = self.q_proj(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        k = self.k_proj(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryPositionalEmbedding,
        start_pos: int = 0,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        q, k, v = self._project_qkv(x)
        q = self.q_norm(rope(q, start_pos)) * self.qk_norm_scale
        k = self.k_norm(rope(k, start_pos)) * self.qk_norm_scale

        # Cache 保存投影后尚未复制的 KV heads。
        if kv_cache is not None:
            k, v = kv_cache.append(k, v)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # 单 Token Decode 可看见全部有效 Cache。多 Token Decode 需要偏移掩码。
        causal = kv_cache is None or start_pos == 0
        mask = None
        if not causal and q.size(-2) > 1:
            queries = start_pos + torch.arange(q.size(-2), device=q.device)
            keys = torch.arange(k.size(-2), device=q.device)
            mask = queries[:, None] >= keys[None, :]

        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.o_proj(attention.transpose(1, 2).flatten(-2))
