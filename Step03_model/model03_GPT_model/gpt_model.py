import torch
from torch import nn

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model01_components.component02_norm import RMSNorm
from Step03_model.model01_components.component03_rope import RotaryPositionalEmbedding
from Step03_model.model01_components.component06_kv_cache import KVCache
from Step03_model.model02_transformer_blocks.transformer_block import TransformerBlock


class GPT(nn.Module):
    def __init__(self, config: BaseModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Parameter(torch.empty(config.vocab_size, config.d_model))
        self.rope = RotaryPositionalEmbedding(config.head_dim, config.context_length, config.rope_theta)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layers)) if config.use_residual_scaling else None
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layers)) if config.use_embedding_residual else None
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        nn.init.normal_(self.embedding, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
        if config.tie_weights:
            self.lm_head.weight = self.embedding

    def forward(self, input_ids: torch.Tensor, kv_cache: list[KVCache] | None = None) -> torch.Tensor:
        start_pos = 0
        if kv_cache is not None:
            if self.training or torch.is_grad_enabled():
                raise ValueError("KV Cache requires eval mode and disabled gradients")
            if len(kv_cache) != len(self.blocks):
                raise ValueError("Each Transformer Block requires one KV Cache")
            if len({id(cache) for cache in kv_cache}) != len(kv_cache):
                raise ValueError("Each Transformer Block requires a distinct KV Cache")
            start_pos = kv_cache[0].length
            if any(cache.length != start_pos for cache in kv_cache):
                raise ValueError("KV Cache lengths mismatch")

        # Flatten IDs for the row lookup, then restore the batch and sequence axes.
        x = self.embedding.index_select(0, input_ids.reshape(-1))
        x = x.reshape(*input_ids.shape, self.config.d_model)
        initial_embedding = x
        for index, block in enumerate(self.blocks):
            if self.resid_lambdas is not None:
                x = self.resid_lambdas[index] * x
            if self.x0_lambdas is not None:
                x = x + self.x0_lambdas[index] * initial_embedding
            cache = None if kv_cache is None else kv_cache[index]
            x = block(x, self.rope, start_pos, cache)
        return self.lm_head(self.final_norm(x))
