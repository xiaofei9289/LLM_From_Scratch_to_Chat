"""使用公共 Corpus 训练真实语料的 Tokenizer，不依赖 Step02。"""

from pathlib import Path

from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import resolve_sources, labeled_documents
from Step01_tokenizer.tokenizer04_train_tokenizer import TokenizerConfig
from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer


# 小规模试跑配置；显式指定本地语料。
SOURCE_CONFIG = SourceConfig(train_source="datasets/raw")  # 显式本地语料目录
TOKENIZER_CONFIG = TokenizerConfig(
    max_chars=300_000,
    doc_cap=2_000,
    vocab_size=1_024,
)
OUTPUT_PATH = Path("outputs/tokenizer.json")


def main():
    sources = resolve_sources(SOURCE_CONFIG)
    documents = (
        text for _, text in labeled_documents(val_limit=0, sources=sources)
    )
    train_tokenizer(TOKENIZER_CONFIG, documents, OUTPUT_PATH)


if __name__ == "__main__":
    main()
