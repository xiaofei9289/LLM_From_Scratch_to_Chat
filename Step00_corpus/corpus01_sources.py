"""获取数据源、运行时解析文件列表，以及共享文档读取入口。"""

import hashlib
import json
import re
from itertools import islice
from pathlib import Path
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
import time
import requests

from .corpus00_config import SourceConfig, ResolvedSources
from .corpus02_reader import iter_documents
from .corpus03_split_train_val import split_documents


# 1. 获取本地文件列表
def list_local_files(
    source: str | Path,
    *,
    pattern: str = "*",
) -> list[Path]:

    path = Path(source)

    if path.is_file():
        return [path]

    if path.is_dir():
        files = sorted(
            p for p in path.glob(pattern)
            if p.is_file()
        )
        return files

    raise FileNotFoundError(f"找不到文件或文件夹: {source}")


# 2. 下载单个文件（包含 .tmp 和重试）
def download_file(
    url: str,
    storage_dir: str | Path,
    *,
    filename: str | None = None,
    timeout: float = 30,
    max_retries: int = 3,
) -> Path:

    # 从 URL 提取文件名
    if filename is None:
        filename = Path(urlparse(url).path).name

    if not filename or Path(filename).name != filename:
        raise ValueError("文件名无效，请指定 filename")

    # 不同 URL 使用不同缓存目录，避免同名文件被错误复用。
    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    folder = Path(storage_dir) / url_hash
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / filename
    temp_path = folder / (filename + ".tmp")

    # 文件已经存在，则跳过下载
    if path.is_file():
        return path

    # 下载失败时自动重试
    for attempt in range(max_retries + 1):
        try:
            with requests.get(
                url, stream=True, timeout=timeout
            ) as response:

                response.raise_for_status()

                # 先下载到临时文件
                with open(temp_path, "wb") as f:
                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):
                        if chunk:
                            f.write(chunk)

            # 下载成功后改名
            temp_path.replace(path)
            return path

        except (requests.RequestException, OSError):
            # 删除未完成的文件
            temp_path.unlink(missing_ok=True)

            if attempt == max_retries:
                raise

            # 等待 1、2、4 秒后重试
            time.sleep(2 ** attempt)

    raise RuntimeError("下载失败")


# 3. 批量下载 Parquet Shards
def download_shards(
    base_url: str,
    shard_ids: range | list[int],
    storage_dir: str | Path,
    *,
    num_workers: int = 1,
) -> list[Path]:

    if num_workers < 1:
        raise ValueError("num_workers 必须 >= 1")

    # 根据编号生成 URL
    urls = [
        f"{base_url.rstrip('/')}/shard_{i:05d}.parquet"
        for i in shard_ids
    ]

    # 单线程：逐个下载
    if num_workers == 1:
        return [
            download_file(url, storage_dir)
            for url in urls
        ]

    # 多线程：同时下载
    def download_one(url):
        return download_file(url, storage_dir)

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        return list(pool.map(download_one, urls))


# Hugging Face 专用数据源：明确指定 dataset、commit 和文件，不影响原 HTTP 路径。
def parse_hf_source(source: str) -> tuple[str, str, str]:
    match = re.fullmatch(
        r"hf://datasets/([^/@]+/[^/@]+)@([0-9a-fA-F]{40})/([^?#]+)", source
    )
    if not match:
        raise ValueError("HF 数据源格式：hf://datasets/组织/仓库@40位commit SHA/文件路径")
    repo_id, revision, filename = match.groups()
    if any(part in ("", ".", "..") for part in filename.split("/")) or "\\" in filename or ":" in filename:
        raise ValueError("HF 文件路径无效")
    return repo_id, revision.lower(), filename


def download_hf_file(source: str, storage_dir: str | Path) -> Path:
    repo_id, revision, filename = parse_hf_source(source)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            'HF 数据源需要 huggingface_hub；可用 uv run --with huggingface-hub 启动。'
        ) from exc

    # local_dir 保留文件名及扩展名（Reader 依赖扩展名），避免缓存 symlink
    # resolve 后变成无扩展名的 blob。不同仓库和 revision 不共用目录。
    key = hashlib.sha256(f"{repo_id}@{revision}".encode()).hexdigest()
    local_dir = Path(storage_dir) / "huggingface" / key
    return Path(hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=filename,
        revision=revision,
        local_dir=local_dir,
    ))


# 4. 统一入口
def get_source_files(
    source: str | Path,
    *,
    storage_dir: str | Path | None = None,
    pattern: str = "*",
    filename: str | None = None,
) -> list[Path]:

    source = str(source)

    # 显式 hf:// 使用 Hub；原有 http(s) URL 仍走原下载器。
    if source.startswith("hf://"):
        if storage_dir is None:
            raise ValueError("网络数据源必须指定 storage_dir")
        if filename is not None:
            raise ValueError("HF 数据源的文件名由 URI 指定")
        return [download_hf_file(source, storage_dir)]

    # 网络数据源
    if source.startswith(("http://", "https://")):

        if storage_dir is None:
            raise ValueError("网络数据源必须指定 storage_dir")

        path = download_file(
            source, storage_dir, filename=filename
        )
        return [path]

    # 本地数据源
    return list_local_files(source, pattern=pattern)


# 5. 在任务启动时确定本次使用的数据源。
def resolve_sources(config: SourceConfig | None = None) -> ResolvedSources:
    if config is None:
        config = SourceConfig()

    download_dir = Path(config.download_dir)
    manifest_path = download_dir / "source_manifest.json"
    train_source = config.train_source
    val_source = config.val_source

    # 保留原有优先级：默认优先使用下载清单，但不在 import 时读取。
    if config.use_manifest and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        train_source = manifest["train"]
        val_source = manifest["val"]

    def resolve_files(source, split):
        # 单个路径、URL 或多个路径均复用已有的 get_source_files。
        items = source if isinstance(source, (list, tuple)) else [source]
        return tuple(
            path.resolve()
            for item in items
            for path in get_source_files(
                item, storage_dir=download_dir / split, pattern=config.file_pattern
            )
        )

    return ResolvedSources(
        train_files=resolve_files(train_source, "train"),
        val_files=None if val_source is None else resolve_files(val_source, "val"),
        text_column=config.text_column,
        txt_delimiter=config.txt_delimiter,
        val_ratio=config.val_ratio,
        seed=config.seed,
    )


# 6. 统一得到 (train/val, 文本)，沿用现有 Reader 和 Split。
def labeled_documents(
    train_limit=None,
    val_limit=None,
    *,
    sources: ResolvedSources | None = None,
):
    """供 Tokenizer Training 和 Data Preparation 共用的文档流。"""
    if sources is None:
        sources = resolve_sources()

    train_docs = iter_documents(
        list(sources.train_files),
        text_column=sources.text_column,
        delimiter=sources.txt_delimiter,
    )

    if sources.val_files is not None:
        # 已有独立验证集：分别读取指定数量，不遍历剩余训练文档。
        for text in islice(train_docs, train_limit):
            yield "train", text
        val_docs = iter_documents(
            list(sources.val_files),
            text_column=sources.text_column,
            delimiter=sources.txt_delimiter,
        )
        for text in islice(val_docs, val_limit):
            yield "val", text
        return

    # 没有独立验证集：保持原来的文档划分规则。
    train_count = 0
    val_count = 0
    for split, text in split_documents(
        train_docs, val_ratio=sources.val_ratio, seed=sources.seed
    ):
        if split == "train" and (train_limit is None or train_count < train_limit):
            train_count += 1
            yield split, text
        elif split == "val" and (val_limit is None or val_count < val_limit):
            val_count += 1
            yield split, text

        if (train_limit is not None and train_count >= train_limit
                and val_limit is not None and val_count >= val_limit):
            break
