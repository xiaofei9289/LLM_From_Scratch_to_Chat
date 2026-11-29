"""公共语料模块测试：不依赖 Tokenizer 或模型。"""

import json

import pytest


from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import (
    labeled_documents, resolve_sources,
)
from Step00_corpus.corpus02_reader import iter_documents
from Step00_corpus.corpus03_split_train_val import split_documents


def test_explicit_train_val(tmp_path):
    train_file = tmp_path / "train.txt"
    val_file = tmp_path / "val.jsonl"
    train_file.write_text("hello<|endoftext|>world", encoding="utf-8")
    val_file.write_text(json.dumps({"text": "validation"}) + "\n", encoding="utf-8")
    sources = resolve_sources(SourceConfig(
        train_source=train_file, val_source=val_file,
    ))
    assert list(labeled_documents(sources=sources)) == [
        ("train", "hello"), ("train", "world"), ("val", "validation"),
    ]
    assert list(labeled_documents(val_limit=0, sources=sources)) == [
        ("train", "hello"), ("train", "world"),
    ]


def test_deterministic_split(tmp_path):
    path = tmp_path / "raw.txt"
    documents = [f"document {i}" for i in range(100)]
    path.write_text("<|endoftext|>".join(documents), encoding="utf-8")
    sources = resolve_sources(SourceConfig(
        train_source=path, val_ratio=0.2, seed=42,
    ))
    expected = list(split_documents(documents, val_ratio=0.2, seed=42))
    assert list(labeled_documents(sources=sources)) == expected
    assert list(labeled_documents(val_limit=0, sources=sources)) == [
        (label, text) for label, text in expected if label == "train"
    ]
    assert list(iter_documents(path, chunk_size=5)) == documents


def test_explicit_sources_ignore_old_manifest(tmp_path):
    train = tmp_path / "train.txt"
    train.write_text("training", encoding="utf-8")
    (tmp_path / "source_manifest.json").write_text(json.dumps({"train": ["missing.txt"], "val": None}))
    sources = resolve_sources(SourceConfig(train_source=train, download_dir=tmp_path))
    assert list(labeled_documents(sources=sources, val_limit=0)) == [("train", "training")]
    with pytest.raises(TypeError):
        SourceConfig(use_manifest=True)


# 4. 使用真实 Parquet 文件验证分批读取、空值过滤和自定义文本列。
def test_parquet_reader(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "sample.parquet"
    documents = ["hello", None, "", "中文", "world"]
    pq.write_table(pa.table({"content": documents, "id": list(range(5))}), path)

    assert list(iter_documents(path, text_column="content", batch_size=2)) == [
        "hello", "中文", "world",
    ]

    # 同时验证 Corpus 统一入口能够读取 Parquet 并传递文本列配置。
    sources = resolve_sources(SourceConfig(
        train_source=path, text_column="content", val_ratio=0,
    ))
    assert list(labeled_documents(sources=sources)) == [
        ("train", "hello"), ("train", "中文"), ("train", "world"),
    ]


# 5. 用固定预期值独立验证划分，而不是用被测函数生成预期结果。
def test_split_reproducibility():
    documents = ["hello", "world", "中文", "hello"]
    # seed=42 时，三个不同文本的 SHA-256 分数约为 0.394、0.257、0.826。
    expected = [
        ("val", "hello"), ("val", "world"), ("train", "中文"), ("val", "hello"),
    ]
    assert list(split_documents(documents, val_ratio=0.5, seed=42)) == expected
    assert list(split_documents(iter(documents), val_ratio=0.5, seed=42)) == expected

    # 顺序改变时，同一个文本的划分不变。
    assert list(split_documents(reversed(documents), val_ratio=0.5, seed=42)) == expected[::-1]

    # 改变 seed 后，固定样本的预期划分也发生改变。
    assert list(split_documents(documents, val_ratio=0.5, seed=43)) == [
        ("val", "hello"), ("train", "world"), ("val", "中文"), ("val", "hello"),
    ]

    # 两个边界比例：不丢失文档，不改变顺序。
    assert list(split_documents(documents, val_ratio=0)) == [("train", t) for t in documents]
    assert list(split_documents(documents, val_ratio=1)) == [("val", t) for t in documents]
