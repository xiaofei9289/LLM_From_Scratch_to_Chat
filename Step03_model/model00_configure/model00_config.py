
from dataclasses import dataclass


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

        # 默认使用 Multi-Head Attention
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads

        # 2. Validate MLP type
        if self.mlp_type not in ("swiglu", "relu2"):
            raise ValueError("Unsupported MLP type")

        # Default FFN hidden dimension
        if self.d_ff is None:
            if self.mlp_type == "swiglu":
                self.d_ff = 8 * self.d_model // 3
            else:
                self.d_ff = 4 * self.d_model

        # 基础参数必须为正数
        if min(
            self.vocab_size,
            self.context_length,
            self.d_model,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.d_ff,
            self.qk_norm_scale,
        ) <= 0:
            raise ValueError("Model dimensions must be positive")

        # Attention Head 维度检查
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        # GQA 分组检查
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

        # RoPE 要求 Head Dimension 为偶数
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

        if self.norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError("norm_eps and rope_theta must be positive")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads
