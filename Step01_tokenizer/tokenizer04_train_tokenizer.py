"""接收训练文档，训练并保存 BPE Tokenizer。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .tokenizer03_train_bpe import train_bpe
from .tokenizer02_tokenizer import ByteLevelBPETokenizer


@dataclass
class TokenizerConfig:
    max_chars: int = 2_000_000_000
    doc_cap: int = 10_000
    vocab_size: int = 32_768

def limited_documents(documents, max_chars, doc_cap):
    used_chars = 0

    for text in documents:
        if used_chars >= max_chars:
            break

        # 两个限制同时生效：单篇不超过 doc_cap，总量不超过 max_chars。
        remaining = max_chars - used_chars
        text = text[:min(doc_cap, remaining)]

        if text:
            used_chars += len(text)
            yield text


# ===== 2. 训练并保存 Tokenizer =====
def train_tokenizer(
    config: TokenizerConfig,
    documents: Iterable[str],
    output_path: str | Path,
) -> ByteLevelBPETokenizer:
    # 调用者提供训练文档；这里不负责下载、读取或划分语料。
    train_texts = limited_documents(documents, config.max_chars, config.doc_cap)
    tables = train_bpe(train_texts, vocab_size=config.vocab_size)

    tokenizer = ByteLevelBPETokenizer(tables.vocab, tables.special_token_to_id)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output_path)

    print(f"Tokenizer 已保存：{output_path}")
    print(f"最终词表大小：{tables.vocab_size}")
    return tokenizer
