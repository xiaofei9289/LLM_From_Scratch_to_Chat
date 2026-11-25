
import torch
import torch.nn as nn


class RotaryPositionalEmbedding(nn.Module):

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 10000.0,
    ):
        super().__init__()

        # 1. RoPE configuration
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        # 2. Precompute cos and sin
        cos, sin = self._precompute_cos_sin()

        # 3. Register non-trainable buffers
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def _precompute_cos_sin(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        # 1. Generate dimension indices
        dim_indices = torch.arange(
            0, self.head_dim, 2,
            dtype=torch.float32,
        )

        # 2. Compute inverse frequencies
        exponents = dim_indices / self.head_dim
        inv_freq = 1.0 / (self.theta ** exponents)

        # 3. Generate token positions
        positions = torch.arange(
            self.max_seq_len,
            dtype=torch.float32,
        )

        # 4. Compute rotation angles
        angles = torch.outer(positions, inv_freq)

        # 5. Compute cos and sin
        cos = torch.cos(angles)
        sin = torch.sin(angles)

        return cos, sin

    def _apply_rotation(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:

        # 1. Save original dtype and convert to FP32
        input_dtype = x.dtype
        x = x.float()

        # 2. Split adjacent dimensions into pairs
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        # 3. Apply 2D rotation
        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos

        # 4. Restore original dimension order
        output = torch.stack(
            (rotated_even, rotated_odd),
            dim=-1,
        )
        output = output.flatten(-2)

        # 5. Restore original dtype
        return output.to(input_dtype)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
    ) -> torch.Tensor:

        # 1. Determine token position range
        # x shape: [B, H, T, head_dim]
        seq_len = x.size(-2)
        end_pos = start_pos + seq_len

        # 2. Check position range
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError("Position out of range")

        # 3. Get cached cos and sin
        cos = self.cos_cached[start_pos:end_pos]
        sin = self.sin_cached[start_pos:end_pos]

        # 4. Apply RoPE
        return self._apply_rotation(x, cos, sin)
