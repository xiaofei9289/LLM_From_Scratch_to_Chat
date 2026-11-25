import torch
import torch.nn as nn

from Step03_model.model00_configure.model00_config import BaseModelConfig

class Embedding(nn.Module):
    def __init__(self, config: BaseModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.d_model
            )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(input_ids)