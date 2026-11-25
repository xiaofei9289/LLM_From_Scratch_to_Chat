"""流式读取 TXT / JSONL / Parquet，只负责读取，不负责划分 Train / Val。"""

import json
from pathlib import Path
from typing import Iterator


def iter_txt_documents(
    path: str | Path,
    delimiter: str = "<|endoftext|>",
    chunk_size: int = 1024 * 1024,
    max_document_chars: int | None = None,
) -> Iterator[str]:
    """分块读取 TXT，按 delimiter 逐篇返回文档。"""
    if not delimiter:
        raise ValueError("delimiter 不能为空")
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if max_document_chars is not None and max_document_chars <= 0:
        raise ValueError("max_document_chars 必须大于 0")

    buffer = ""

    with open(path, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break

            parts = (buffer + chunk).split(delimiter)

            for doc in parts[:-1]:
                if max_document_chars is not None and len(doc) > max_document_chars:
                    raise ValueError("文档过长")
                if doc:
                    yield doc

            buffer = parts[-1]

            # 允许 buffer 末尾包含尚未读全的分隔符
            if max_document_chars is not None:
                if len(buffer) > max_document_chars + len(delimiter) - 1:
                    raise ValueError("文档过长")

    if buffer:
        if max_document_chars is not None and len(buffer) > max_document_chars:
            raise ValueError("文档过长")
        yield buffer


def iter_jsonl_documents(
    path: str | Path,
    text_column: str = "text",
) -> Iterator[str]:
    """逐行读取 JSONL 中的文本字段。"""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)
            text = record[text_column]
            if isinstance(text, str) and text:
                yield text


def iter_parquet_documents(
    path: str | Path,
    text_column: str = "text",
    batch_size: int = 1024,
) -> Iterator[str]:
    """使用 PyArrow 分批读取 Parquet。"""
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")

    # 只有读取 Parquet 时才需要安装 pyarrow
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(path)
    try:
        for batch in parquet_file.iter_batches(
            columns=[text_column],
            batch_size=batch_size,
        ):
            for text in batch.column(0).to_pylist():
                if isinstance(text, str) and text:
                    yield text
    finally:
        parquet_file.close()


def iter_documents(
    files: str | Path | list[Path],
    *,
    delimiter: str = "<|endoftext|>",
    text_column: str = "text",
    chunk_size: int = 1024 * 1024,
    batch_size: int = 1024,
    max_document_chars: int | None = None,
) -> Iterator[str]:
    """统一入口：把文件转成文档流；不判断 Train / Val。"""
    if isinstance(files, (str, Path)):
        files = [Path(files)]

    for file in files:
        path = Path(file)
        suffix = path.suffix.lower()

        if suffix == ".txt":
            yield from iter_txt_documents(
                path,
                delimiter=delimiter,
                chunk_size=chunk_size,
                max_document_chars=max_document_chars,
            )
        elif suffix == ".jsonl":
            yield from iter_jsonl_documents(path, text_column=text_column)
        elif suffix == ".parquet":
            yield from iter_parquet_documents(
                path,
                text_column=text_column,
                batch_size=batch_size,
            )
        else:
            raise ValueError(f"暂不支持的文件类型: {path}")
