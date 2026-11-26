import torch
import torch.nn as nn
import torch.nn.functional as F

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model01_components.component02_norm import RMSNorm
from Step03_model.model01_components.component03_rope import RotaryPositionalEmbedding
from Step03_model.model01_components.component06_kv_cache import KVCache


class CausalSelfAttention(nn.Module):

    def __init__(self, config: BaseModelConfig):
        super().__init__()

        # 1. Attention configuration
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim

        # 2. GQA configuration
        self.n_rep = self.n_heads // self.n_kv_heads
        self.native_gqa = False
        kv_dim = self.n_kv_heads * self.head_dim

        # 3. QKV projections
        self.q_proj = nn.Linear(
            self.d_model, self.d_model, bias=False
        )

        self.k_proj = nn.Linear(
            self.d_model, kv_dim, bias=False
        )

        self.v_proj = nn.Linear(
            self.d_model, kv_dim, bias=False
        )

        # 4. QK normalization
        self.q_norm = RMSNorm(
            dim=self.head_dim,
            eps=config.norm_eps,
            affine=False,
        )

        self.k_norm = RMSNorm(
            dim=self.head_dim,
            eps=config.norm_eps,
            affine=False,
        )

        self.qk_norm_scale = config.qk_norm_scale

        # 5. Output projection
        self.o_proj = nn.Linear(
            self.d_model, self.d_model, bias=False
        )

    def _project_qkv(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        batch_size, seq_len, _ = x.shape

        # 1. Compute Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Split attention heads
        q = q.reshape(
            batch_size, seq_len,
            self.n_heads, self.head_dim,
        )

        k = k.reshape(
            batch_size, seq_len,
            self.n_kv_heads, self.head_dim,
        )

        v = v.reshape(
            batch_size, seq_len,
            self.n_kv_heads, self.head_dim,
        )

        # 3. [B, T, H, D] -> [B, H, T, D]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        return q, k, v

    def _repeat_kv(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        # 1. MHA: no repetition needed
        if self.n_rep == 1:
            return x

        # 2. GQA / MQA: repeat KV heads
        return x.repeat_interleave(
            self.n_rep, dim=1
        )

    def _merge_heads(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        batch_size, _, seq_len, _ = x.shape

        # 1. [B, H, T, D] -> [B, T, H, D]
        x = x.transpose(1, 2)

        # 2. [B, T, H, D] -> [B, T, d_model]
        x = x.reshape(
            batch_size, seq_len, self.d_model
        )

        return x

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryPositionalEmbedding,
        start_pos: int = 0,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:

        # 1. Compute Q, K, V
        q, k, v = self._project_qkv(x)

        # 2. Apply shared RoPE
        q = rope(q, start_pos=start_pos)
        k = rope(k, start_pos=start_pos)

        # 3. Apply QK normalization
        q = self.q_norm(q)
        k = self.k_norm(k)

        # 4. Optional QK scaling
        if self.qk_norm_scale != 1.0:
            q = q * self.qk_norm_scale
            k = k * self.qk_norm_scale

        # 5. 缓存完成 RoPE、QK Norm 和缩放后的 K，以及 V。
        #    在 GQA 扩展之前缓存，避免重复存储 KV Heads。
        if kv_cache is not None:
            k, v = kv_cache.append(k, v)

        # 6. Expand KV heads for GQA / MQA
        # 无 Cache 的路径可选原生 GQA；保留原推理 Cache 路径。
        use_gqa = self.native_gqa and self.n_rep > 1 and kv_cache is None
        if not use_gqa:
            k = self._repeat_kv(k)
            v = self._repeat_kv(v)

        # 7. Causal Attention：普通训练 / Prefill 使用标准因果掩码。
        is_causal = kv_cache is None or start_pos == 0
        attn_mask = None

        # 单 Token Decode 可以关注全部已缓存位置，不需要额外掩码。
        # 若一次 Decode 多个 Token，则用绝对位置构建偏移因果掩码。
        if kv_cache is not None and start_pos > 0 and q.size(-2) > 1:
            q_pos = torch.arange(start_pos, start_pos + q.size(-2), device=q.device)
            k_pos = torch.arange(k.size(-2), device=q.device)
            attn_mask = q_pos[:, None] >= k_pos[None, :]

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            enable_gqa=use_gqa,
        )

        # 8. Merge attention heads
        output = self._merge_heads(output)

        # 9. Output projection
        return self.o_proj(output)
