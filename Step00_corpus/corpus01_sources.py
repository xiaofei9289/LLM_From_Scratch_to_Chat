"""语料下载、文件列表解析及共享文档流。"""
import hashlib
import re
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from .corpus00_config import DownloadConfig, ResolvedSources, SourceConfig
from .corpus02_reader import iter_documents
from .corpus03_split_train_val import split_documents

OFFICIAL = "https://huggingface.co"
MIRROR = "https://hf-mirror.com"


def verify_file(path, sha256):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            raise ValueError(f"SHA256 mismatch: {path}")


def network_failure(error):
    import httpx
    from huggingface_hub.errors import LocalEntryNotFoundError, XetDownloadError

    while isinstance(error, (LocalEntryNotFoundError, XetDownloadError)) and error.__cause__:
        error = error.__cause__
    status = getattr(getattr(error, "response", None), "status_code", None)
    return isinstance(error, (httpx.NetworkError, httpx.TimeoutException,
                              httpx.ProxyError, httpx.RemoteProtocolError)) or status in (408, 429, 500, 502, 503, 504)


def download_corpus(repo_id, revision, files, storage_dir, *, download=None):
    """files: {仓库内文件路径: SHA256}。返回 {文件名: (本地路径, 来源)}。"""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use a pinned 40-character commit SHA")
    if not files or any(not re.fullmatch(r"[0-9a-f]{64}", sha) or
                        any(part in ("", ".", "..") for part in name.split("/")) or
                        any(c in name for c in "\\:*?[]") for name, sha in files.items()):
        raise ValueError("Use exact file paths and SHA256 identities")
    policy = download or DownloadConfig.from_env()
    key = hashlib.sha256(f"{repo_id}@{revision}".encode()).hexdigest()
    root = Path(storage_dir) / "huggingface" / key
    result = {}
    for name, sha in files.items():
        path = root / name
        if path.exists():
            verify_file(path, sha)
            result[name] = (path, "verified_local")
    missing = [name for name in files if name not in result]
    if not missing:
        return result
    if policy.mode == "local":
        raise FileNotFoundError(f"Local-only: missing {missing}")
    from huggingface_hub import snapshot_download

    endpoints = {"auto": (OFFICIAL, MIRROR), "official": (OFFICIAL,), "mirror": (MIRROR,)}[policy.mode]
    root.mkdir(parents=True, exist_ok=True)
    for endpoint in endpoints:
        with TemporaryDirectory(dir=root) as temp:
            stage = Path(temp)
            try:
                snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision,
                                  allow_patterns=missing, local_dir=stage, endpoint=endpoint,
                                  token=False, max_workers=policy.max_workers, etag_timeout=policy.etag_timeout)
            except Exception as error:
                if endpoint == endpoints[-1] or not network_failure(error):
                    raise
                print(f"Official download failed; trying {MIRROR}", flush=True)
                continue
            # 先验证整个缺失批次，再发布；不覆盖旧文件。
            for name in missing:
                verify_file(stage / name, files[name])
            for name in missing:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.hardlink_to(stage / name)
                result[name] = (path, endpoint)
            return result


def get_source_files(source, *, storage_dir=None, pattern="*", download=None):
    if isinstance(source, dict):
        files = download_corpus(**source, storage_dir=storage_dir, download=download)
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
            pattern=config.file_pattern, download=config.download))

    return ResolvedSources(resolve(config.train_source, "train"),
        None if config.val_source is None else resolve(config.val_source, "val"),
        config.text_column, config.txt_delimiter, config.val_ratio, config.seed)


def labeled_documents(train_limit=None, val_limit=None, *, sources=None):
    """Shared by BPE training and model dataset preparation."""
    sources = sources or resolve_sources()

    def docs(files):
        return iter_documents(list(files), text_column=sources.text_column, delimiter=sources.txt_delimiter)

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
