"""语料下载、文件列表解析及共享文档流。"""
import hashlib
import os
import re
from itertools import islice
from pathlib import Path

from .corpus00_config import ResolvedSources, SourceConfig
from .corpus02_reader import iter_documents

def download_corpus(repo_id, revision, files, storage_dir, *, endpoint=None, local_files_only=False):
    """让 HF 管理下载状态，仅返回本次校验通过的固定文件。"""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo_id)
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use a pinned 40-character commit SHA")
    if not files or any(not re.fullmatch(r"[0-9a-f]{64}", sha) or
                        any(part in ("", ".", "..") for part in name.split("/")) or
                        any(char in name for char in "\\:*?[]") for name, sha in files.items()):
        raise ValueError("Use exact file paths and SHA256 identities")

    endpoint = endpoint or os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    root = Path(storage_dir) / repo_id / revision
    snapshot_download(
        repo_id=repo_id, repo_type="dataset", revision=revision,
        allow_patterns=list(files), local_dir=root, endpoint=endpoint,
        local_files_only=local_files_only, token=False,
    )
    result = {}
    for name, expected in files.items():
        path = root / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA256 mismatch: {path}")
        result[name] = (path, endpoint)
    return result


def get_source_files(source, *, storage_dir=None, pattern="*"):
    if isinstance(source, dict):
        files = download_corpus(**source, storage_dir=storage_dir)
        return [files[name][0] for name in source["files"]]
    path = Path(source)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.glob(pattern) if p.is_file())
    raise FileNotFoundError(path)


def resolve_sources(config=None):
    config = config or SourceConfig()

    def resolve(source, split):
        items = source if isinstance(source, (list, tuple)) else [source]
        return tuple(p.resolve() for item in items for p in get_source_files(
            item, storage_dir=Path(config.download_dir) / split,
            pattern=config.file_pattern))

    return ResolvedSources(resolve(config.train_source, "train"),
        None if config.val_source is None else resolve(config.val_source, "val"),
        config.text_column, config.txt_delimiter, config.val_ratio, config.seed)


def split_documents(documents, val_ratio=0.01, seed=42):
    """同一内容始终进同一个集合，读取顺序保持不变。"""
    if not 0 <= val_ratio <= 1:
        raise ValueError("val_ratio 必须在 0~1 之间")
    for text in documents:
        digest = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).digest()
        score = int.from_bytes(digest[:4], "big") / 2**32
        yield ("val" if score < val_ratio else "train"), text


def labeled_documents(train_limit=None, val_limit=None, *, sources=None):
    """Shared by BPE training and model dataset preparation."""
    sources = sources or resolve_sources()

    def docs(files):
        return iter_documents(files, text_column=sources.text_column, delimiter=sources.txt_delimiter)

    train = docs(sources.train_files)
    if sources.val_files is not None:
        for text in islice(train, train_limit):
            yield "train", text
        for text in islice(docs(sources.val_files), val_limit):
            yield "val", text
        return
    limits = {"train": train_limit, "val": val_limit}
    counts = {"train": 0, "val": 0}
    for split, text in split_documents(train, val_ratio=sources.val_ratio, seed=sources.seed):
        if limits[split] is None or counts[split] < limits[split]:
            counts[split] += 1
            yield split, text
        if all(limits[k] is not None and counts[k] >= limits[k] for k in limits):
            break
