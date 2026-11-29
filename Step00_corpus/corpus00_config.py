"""原始语料来源和读取、划分配置。"""

from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class DownloadConfig:
    """Public HF corpus transfer policy; does not change dataset identity."""
    mode: str = "auto"
    etag_timeout: float = 10
    max_workers: int = 8

    def __post_init__(self):
        if self.mode not in ("auto", "official", "mirror", "local"):
            raise ValueError("download.mode must be auto, official, mirror or local")
        if (not isinstance(self.etag_timeout, (int, float))
                or isinstance(self.etag_timeout, bool) or not 0 < self.etag_timeout < float("inf")):
            raise ValueError("etag_timeout must be positive and finite")
        if type(self.max_workers) is not int or self.max_workers < 1:
            raise ValueError("max_workers must be a positive integer")

    @classmethod
    def from_env(cls):
        return cls(
            mode=os.environ.get("LLM_CORPUS_DOWNLOAD_MODE", "auto"),
            etag_timeout=float(os.environ.get("LLM_CORPUS_ETAG_TIMEOUT", "10")),
            max_workers=int(os.environ.get("LLM_CORPUS_MAX_WORKERS", "8")),
        )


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
    download: DownloadConfig | dict | None = None

    def __post_init__(self):
        if isinstance(self.download, dict):
            self.download = DownloadConfig(**self.download)
        elif self.download is not None and not isinstance(self.download, DownloadConfig):
            raise TypeError("download must be a DownloadConfig or mapping")


@dataclass(frozen=True)
class ResolvedSources:
    """本次任务确定的文件列表和读取规则，不再重新扫描目录。"""
    train_files: tuple[Path, ...]
    val_files: tuple[Path, ...] | None
    text_column: str
    txt_delimiter: str
    val_ratio: float
    seed: int
