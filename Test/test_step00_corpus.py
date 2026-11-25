"""公共语料模块测试：不依赖 Tokenizer 或模型。"""

import json

from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import labeled_documents, resolve_sources
from Step00_corpus.corpus02_reader import iter_documents
from Step00_corpus.corpus03_split_train_val import split_documents


def test_explicit_train_val(tmp_path):
    train_file = tmp_path / "train.txt"
    val_file = tmp_path / "val.jsonl"
    train_file.write_text("hello<|endoftext|>world", encoding="utf-8")
    val_file.write_text(json.dumps({"text": "validation"}) + "\n", encoding="utf-8")
    sources = resolve_sources(SourceConfig(
        train_source=train_file, val_source=val_file, use_manifest=False,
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
        train_source=path, use_manifest=False, val_ratio=0.2, seed=42,
    ))
    expected = list(split_documents(documents, val_ratio=0.2, seed=42))
    assert list(labeled_documents(sources=sources)) == expected
    assert list(labeled_documents(val_limit=0, sources=sources)) == [
        (label, text) for label, text in expected if label == "train"
    ]
    assert list(iter_documents(path, chunk_size=5)) == documents


def test_manifest(tmp_path):
    train_file = tmp_path / "train.txt"
    val_file = tmp_path / "val.txt"
    train_file.write_text("training", encoding="utf-8")
    val_file.write_text("validation", encoding="utf-8")
    (tmp_path / "source_manifest.json").write_text(json.dumps({
        "train": [str(train_file)], "val": [str(val_file)],
    }), encoding="utf-8")
    sources = resolve_sources(SourceConfig(download_dir=tmp_path))
    assert list(labeled_documents(sources=sources)) == [
        ("train", "training"), ("val", "validation"),
    ]
