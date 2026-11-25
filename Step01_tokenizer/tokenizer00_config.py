"""BPE Tokenizer 训练配置。"""

from dataclasses import dataclass


@dataclass
class TokenizerConfig:
    max_chars: int = 2_000_000_000  # 最多使用多少训练字符
    doc_cap: int = 10_000           # 每篇文档最多取多少字符
    vocab_size: int = 32_768        # 目标词表大小（包含特殊 Token）
