
import torch
import torch.nn as nn


class RMSNorm(nn.Module):

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        affine: bool = True,
    ):
        super().__init__()

        # 1. Numerical stability
        self.eps = eps

        # 2. Optional learnable scaling parameter
        self.weight = (
            nn.Parameter(torch.ones(dim))
            if affine else None
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        # 1. Save original dtype
        input_dtype = x.dtype

        # 2. Convert to FP32
        x = x.float()

        # 3. Compute mean of squares
        mean_square = x.pow(2).mean(
            dim=-1,
            keepdim=True,
        )

        # 4. Compute inverse RMS
        inv_rms = torch.rsqrt(
            mean_square + self.eps
        )

        # 5. Normalize
        x = x * inv_rms

        # 6. Apply optional learnable scaling
        if self.weight is not None:
            x = x * self.weight

        # 7. Restore original dtype
        return x.to(input_dtype)
