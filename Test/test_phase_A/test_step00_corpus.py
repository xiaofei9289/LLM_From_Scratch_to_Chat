"""公共语料模块测试：不依赖 Tokenizer 或模型。"""

import json
from unittest.mock import MagicMock, Mock

import pytest
import requests

from Step00_corpus import corpus01_sources as source_module

from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import (
    download_file, download_shards, labeled_documents, resolve_sources,
)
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
        train_source=path, use_manifest=False, text_column="content", val_ratio=0,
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


# 模拟 HTTP 响应，只替换网络请求，保留真实的文件写入、缓存和重试逻辑。
def mock_response(chunks):
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = chunks
    return response


# 6. 验证下载内容完整，成功后不遗留临时文件。
def test_download_file(tmp_path, monkeypatch):
    url = "https://example.test/data/sample.txt"
    get = Mock(return_value=mock_response([b"hello", b"", b" world"]))
    monkeypatch.setattr(source_module.requests, "get", get)

    path = download_file(url, tmp_path)

    assert path.name == "sample.txt"
    assert path.read_bytes() == b"hello world"
    assert not list(tmp_path.rglob("*.tmp"))
    get.assert_called_once_with(url, stream=True, timeout=30)


# 7. 同一个 URL 复用缓存；不同 URL 即使文件同名也不会混用缓存。
def test_download_cache(tmp_path, monkeypatch):
    url_a = "https://example.test/a/sample.txt"
    url_b = "https://example.test/b/sample.txt"
    get = Mock(side_effect=[mock_response([b"first"]), mock_response([b"second"])])
    monkeypatch.setattr(source_module.requests, "get", get)

    path_a = download_file(url_a, tmp_path)
    assert download_file(url_a, tmp_path) == path_a
    assert get.call_count == 1

    path_b = download_file(url_b, tmp_path)
    assert path_a != path_b
    assert path_a.read_bytes() == b"first"
    assert path_b.read_bytes() == b"second"
    assert download_file(url_b, tmp_path) == path_b
    assert get.call_count == 2


# 8. 模拟下载中途断开：清理 .tmp 后重试，最终内容不能混入失败的字节。
def test_download_retry(tmp_path, monkeypatch):
    def interrupted_chunks():
        yield b"incomplete"
        raise requests.ConnectionError("simulated interrupted download")

    get = Mock(side_effect=[
        mock_response(interrupted_chunks()), mock_response([b"complete"]),
    ])
    monkeypatch.setattr(source_module.requests, "get", get)

    # 记录等待时间，但不真正等待；等待前应已清理失败的临时文件。
    delays = []

    def check_sleep(seconds):
        assert not list(tmp_path.rglob("*.tmp"))
        delays.append(seconds)

    monkeypatch.setattr(source_module.time, "sleep", check_sleep)

    path = download_file("https://example.test/data.txt", tmp_path, max_retries=1)

    assert path.read_bytes() == b"complete"
    assert get.call_count == 2
    assert delays == [1]
    assert not list(tmp_path.rglob("*.tmp"))


# 9. 重试次数耗尽时，必须报告失败，不能把未完成的文件当作缓存。
def test_download_retry_exhausted(tmp_path, monkeypatch):
    def interrupted_chunks():
        yield b"incomplete"
        raise requests.ConnectionError("simulated interrupted download")

    get = Mock(side_effect=lambda *args, **kwargs: mock_response(interrupted_chunks()))
    sleep = Mock()
    monkeypatch.setattr(source_module.requests, "get", get)
    monkeypatch.setattr(source_module.time, "sleep", sleep)

    with pytest.raises(requests.ConnectionError):
        download_file("https://example.test/data.txt", tmp_path, max_retries=2)

    assert get.call_count == 3  # 首次尝试 + 两次重试
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2]
    assert not list(tmp_path.rglob("*.tmp"))
    assert not list(tmp_path.rglob("data.txt"))


# 10. 走真实多线程下载分支，验证 URL、文件内容和返回顺序。
def test_download_shards(tmp_path, monkeypatch):
    base_url = "https://example.test/shards"
    shard_ids = [2, 0, 1]
    payloads = {
        f"{base_url}/shard_{i:05d}.parquet": f"shard {i}".encode("utf-8")
        for i in shard_ids
    }

    # 每次调用生成独立响应，避免不同线程共享同一个响应对象。
    def fake_get(url, *, stream, timeout):
        return mock_response([payloads[url]])

    monkeypatch.setattr(source_module.requests, "get", fake_get)
    paths = download_shards(base_url, shard_ids, tmp_path, num_workers=2)

    assert [p.name for p in paths] == [f"shard_{i:05d}.parquet" for i in shard_ids]
    assert [p.read_bytes() for p in paths] == [f"shard {i}".encode() for i in shard_ids]
    assert len(list(tmp_path.rglob("*.parquet"))) == len(shard_ids)
    assert not list(tmp_path.rglob("*.tmp"))
