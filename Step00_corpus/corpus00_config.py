"""原始语料来源和读取、划分配置。"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class SourceConfig:
    # 支持本地路径、HTTP URL 和 hf://datasets/组织/仓库@commit SHA/文件路径。
    # 未提供独立验证集时，train_source 表示待划分的原始语料。
    train_source: str | Path | list[str | Path] = "datasets/raw"
    val_source: str | Path | list[str | Path] | None = None
    download_dir: str | Path = Path("datasets/downloads")
    use_manifest: bool = True  # False：直接使用上面指定的本地或网络数据源
    file_pattern: str = "*"
    text_column: str = "text"
    txt_delimiter: str = "<|endoftext|>"
    val_ratio: float = 0.01
    seed: int = 42


@dataclass(frozen=True)
class ResolvedSources:
    """本次任务确定的文件列表和读取规则，不再重新扫描目录。"""
    train_files: tuple[Path, ...]
    val_files: tuple[Path, ...] | None
    text_column: str
    txt_delimiter: str
    val_ratio: float
    seed: int
