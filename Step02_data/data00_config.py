"""GPT 预训练数据准备配置。"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class DataConfig:
    train_limit: int | None = None  # 最多处理多少篇训练文档；None 表示全部
    val_limit: int | None = None    # 最多处理多少篇验证文档；None 表示全部
    context_length: int = 256      # GPT 每个训练样本的输入长度
    output_dir: str | Path = "outputs/data/v001"  # 每次准备新数据时使用新版本目录
    tokenizer_path: str | Path = "outputs/tokenizer.json"  # 本次编码使用的词表

    # 仅控制数据编码；PyTorch DataLoader 的 num_workers 单独配置。
    encoding_workers: int = 1
    encoding_threads: int = 8
    encode_batch_size: int = 256
    shard_cache_dir: str | Path | None = None
