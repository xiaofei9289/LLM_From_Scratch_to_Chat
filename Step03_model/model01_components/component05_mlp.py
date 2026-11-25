
import torch
import torch.nn as nn
import torch.nn.functional as F

from Step03_model.model00_configure.model00_config import BaseModelConfig


# ============================================================
# 1. SwiGLU MLP (CS336)
# ============================================================

class SwiGLU(nn.Module):

    def __init__(self, config: BaseModelConfig):
        super().__init__()

        # Gate projection (W1)
        self.gate_proj = nn.Linear(
            config.d_model,
            config.d_ff,
            bias=False,
        )

        # Up projection (W3)
        self.up_proj = nn.Linear(
            config.d_model,
            config.d_ff,
            bias=False,
        )

        # Down projection (W2)
        self.down_proj = nn.Linear(
            config.d_ff,
            config.d_model,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # 1. Gate projection
        gate = self.gate_proj(x)

        # 2. SiLU activation
        gate = F.silu(gate)

        # 3. Up projection
        up = self.up_proj(x)

        # 4. Element-wise multiplication
        hidden = gate * up

        # 5. Down projection
        output = self.down_proj(hidden)

        return output


# ============================================================
# 2. ReLU Squared MLP (Nanochat)
# ============================================================

class ReLUSquaredMLP(nn.Module):

    def __init__(self, config: BaseModelConfig):
        super().__init__()

        # Up projection
        self.up_proj = nn.Linear(
            config.d_model,
            config.d_ff,
            bias=False,
        )

        # Down projection
        self.down_proj = nn.Linear(
            config.d_ff,
            config.d_model,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # 1. Up projection
        hidden = self.up_proj(x)

        # 2. ReLU activation
        hidden = F.relu(hidden)

        # 3. Square
        hidden = hidden.square()

        # 4. Down projection
        output = self.down_proj(hidden)

        return output


# ============================================================
# 3. Unified MLP
# ============================================================

class MLP(nn.Module):

    def __init__(self, config: BaseModelConfig):
        super().__init__()

        if config.mlp_type == "swiglu":
            self.mlp = SwiGLU(config)
        else:
            self.mlp = ReLUSquaredMLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        return self.mlp(x)
