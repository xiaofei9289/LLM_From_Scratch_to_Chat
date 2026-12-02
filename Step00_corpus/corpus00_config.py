"""原始语料来源和读取、划分配置。"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class SourceConfig:
    # 本地路径，或 {repo_id, revision, files: {文件名: SHA256}}。
    # 未提供独立验证集时，train_source 表示待划分的原始语料。
    train_source: str | Path | dict | list[str | Path | dict] = "datasets/raw"
    val_source: str | Path | dict | list[str | Path | dict] | None = None
    download_dir: str | Path = Path("datasets/downloads")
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
