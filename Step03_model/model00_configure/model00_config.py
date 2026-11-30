
from dataclasses import dataclass
import math


@dataclass
class BaseModelConfig:

    # 1. Vocabulary
    vocab_size: int

    # 2. Context
    context_length: int = 2048

    # 3. Model Architecture
    d_model: int = 768
    n_layers: int = 12

    # 4. Attention
    n_heads: int = 12
    n_kv_heads: int | None = None
    qk_norm_scale: float = 1.0

    # 5. Feed Forward Network, default is SwiGLU
    mlp_type: str = "swiglu"
    d_ff: int | None = None

    # 6. Normalization
    norm_eps: float = 1e-5

    # 7. Rotary Position Embedding
    rope_theta: float = 10000.0


    # 8. Weight tying
    tie_weights: bool = True

    # 9. Residual optimization
    use_residual_scaling: bool = False
    use_embedding_residual: bool = False

    
    def __post_init__(self):

        for name in ("vocab_size", "context_length", "d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff"):
            value = getattr(self, name)
            if value is None and name in ("n_kv_heads", "d_ff"):
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        # 默认使用 Multi-Head Attention
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads

        # 2. Validate architecture choices.
        if not isinstance(self.mlp_type, str) or self.mlp_type not in ("swiglu", "relu2"):
            raise ValueError("Unsupported MLP type")

        for name in ("tie_weights", "use_residual_scaling", "use_embedding_residual"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean.")

        # Default FFN hidden dimension
        if self.d_ff is None:
            if self.mlp_type == "swiglu":
                self.d_ff = 8 * self.d_model // 3
            else:
                self.d_ff = 4 * self.d_model

        # Float-valued architecture parameters must be finite positive numbers.
        # bool is an int subclass in Python, so reject it explicitly.
        for name in ("qk_norm_scale", "norm_eps", "rope_theta"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite positive number.")
            try:
                is_finite = math.isfinite(value)
            except OverflowError:
                is_finite = False
            if not is_finite or value <= 0:
                raise ValueError(f"{name} must be a finite positive number.")

        # Attention Head 维度检查
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        # GQA 分组检查
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

        # RoPE 要求 Head Dimension 为偶数
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads
