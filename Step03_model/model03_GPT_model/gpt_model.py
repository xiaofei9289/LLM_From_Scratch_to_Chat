import torch
import torch.nn as nn

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model01_components.component01_embedding import Embedding
from Step03_model.model01_components.component02_norm import RMSNorm
from Step03_model.model01_components.component03_rope import RotaryPositionalEmbedding
from Step03_model.model02_transformer_blocks.transformer_block import TransformerBlock
from Step03_model.model01_components.component06_kv_cache import KVCache


class GPT(nn.Module):

    def __init__(self, config: BaseModelConfig):
        super().__init__()

        self.config = config
        self.bf16_residual = False

        # 1. Token embedding
        self.embedding = Embedding(config)

        # 2. Shared RoPE
        self.rope = RotaryPositionalEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.context_length,
            theta=config.rope_theta,
        )

        # 3. Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.n_layers)
        ])

        # 4. Optional residual scaling
        self.resid_lambdas = None

        if config.use_residual_scaling:
            self.resid_lambdas = nn.Parameter(
                torch.ones(config.n_layers)
            )

        # 5. Optional initial embedding residual
        self.x0_lambdas = None

        if config.use_embedding_residual:
            self.x0_lambdas = nn.Parameter(
                torch.zeros(config.n_layers)
            )

        # 6. Final RMSNorm
        self.final_norm = RMSNorm(
            dim=config.d_model,
            eps=config.norm_eps,
        )

        # 7. Language model head
        self.lm_head = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False,
        )

        # 8. Weight initialization
        self.apply(self._init_weights)

        # 9. Optional weight tying
        if config.tie_weights:
            self.lm_head.weight = self.embedding.embedding.weight

    def configure_runtime(self, *, native_gqa: bool, bf16_residual: bool) -> None:
        """设置非持久化运行时选项，不改变模型参数或 Checkpoint 结构。"""
        if type(native_gqa) is not bool:
            raise ValueError("native_gqa must be a boolean")
        if type(bf16_residual) is not bool:
            raise ValueError("bf16_residual must be a boolean")

        # Validate first, then update the model and all Attention blocks together.
        self.bf16_residual = bf16_residual
        for block in self.blocks:
            block.attention.native_gqa = native_gqa

    @staticmethod
    def _init_weights(module: nn.Module):

        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: list[KVCache] | None = None,
    ) -> torch.Tensor:

        # KV Cache 仅用于推理；训练仍然使用原有 Forward 接口。
        start_pos = 0
        if kv_cache is not None:
            if self.training or torch.is_grad_enabled():
                raise ValueError("KV Cache requires eval mode and disabled gradients")
            if len(kv_cache) != len(self.blocks):
                raise ValueError("Each Transformer Block requires one KV Cache")
            # 各层同步推进；在进入所有 Block 之前确定本轮的位置。
            start_pos = kv_cache[0].length
            if any(cache.length != start_pos for cache in kv_cache):
                raise ValueError("KV Cache lengths mismatch")
            # 每层必须持有独立的 Cache，不能通过列表乘法复用同一对象。
            if len({id(cache) for cache in kv_cache}) != len(kv_cache):
                raise ValueError("Each Transformer Block requires a distinct KV Cache")

        # 1. Token embedding
        x = self.embedding(input_ids)
        if self.bf16_residual and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))

        # 2. Save initial embedding
        x0 = x

        # 3. Transformer blocks
        for i, block in enumerate(self.blocks):

            # Optional residual scaling
            if self.resid_lambdas is not None:
                x = self.resid_lambdas[i] * x

            # Optional initial embedding residual
            if self.x0_lambdas is not None:
                x = x + self.x0_lambdas[i] * x0

            # Transformer block with shared RoPE
            x = block(
                x,
                rope=self.rope,
                start_pos=start_pos,
                kv_cache=None if kv_cache is None else kv_cache[i],
            )

        # 4. Final normalization
        x = self.final_norm(x)

        # 5. Compute logits
        logits = self.lm_head(x)

        return logits
