"""使用公共 Corpus 和已训练的 Tokenizer 准备模型训练数据。"""

from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import resolve_sources
from Step02_data.data07_prepare_dataset import DataConfig
from Step02_data.data07_prepare_dataset import prepare_dataset


# 与 Step01 Workflow 使用同样的语料来源和划分配置。
SOURCE_CONFIG = SourceConfig(train_source="datasets/raw")  # 显式本地语料目录
DATA_CONFIG = DataConfig(
    train_limit=1_000,
    val_limit=100,
    context_length=128,
    output_dir="outputs/data_trial/v001",
    tokenizer_path="outputs/tokenizer.json",
)


def main():
    sources = resolve_sources(SOURCE_CONFIG)
    prepare_dataset(DATA_CONFIG, sources=sources)


if __name__ == "__main__":
    main()
