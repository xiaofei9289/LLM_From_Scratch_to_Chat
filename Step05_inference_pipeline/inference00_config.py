"""Stage 5 推理配置。

新 Checkpoint 自动恢复模型配置；旧 Checkpoint 仍使用下面的 build_model_config。
"""

from dataclasses import dataclass

from Step03_model.model00_configure.model00_config import BaseModelConfig


@dataclass
class InferenceConfig:
    # 1. 文件路径
    checkpoint_path: str = "outputs/checkpoints_scaling_2000/checkpoint_step_2000.pt"
    tokenizer_path: str = "outputs/tokenizer.json"

    # 2. 文本生成
    prompt: str = "Once upon a time"
    max_new_tokens: int = 100
    greedy: bool = False
    temperature: float = 0.8
    top_k: int | None = None
    stop_at_eos: bool = False  # 当前预训练语料只使用 BOS 作为边界

    # 3. 运行环境
    device: str = "auto"
    seed: int | None = 42
    use_kv_cache: bool = True


def build_model_config(vocab_size: int) -> BaseModelConfig:
    """旧 Checkpoint 回退方案：Workflow 使用过的小模型结构。"""
    return BaseModelConfig(
        vocab_size=vocab_size,
        context_length=128,
        d_model=128,
        n_layers=2,
        n_heads=4,
        d_ff=512,
    )
