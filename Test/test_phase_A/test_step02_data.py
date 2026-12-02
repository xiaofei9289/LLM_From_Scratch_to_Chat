"""Step02 验收：人工 Token IDs、边界情况及小规模本地语料集成测试。"""

import hashlib
import json
from dataclasses import replace
import pickle
from itertools import islice

import numpy as np
import pytest
import torch

from Step02_data.data02_binary_writer import TokenBinWriter
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data04_index_builder import (
    build_and_save_indices, build_document_index, build_sample_index, build_shuffle_index,
)
from Step02_data.data05_get_dataset import GPTDataset
from Step02_data.data06_data_loader import (
    InfiniteCyclicBatchSampler, build_cyclic_dataloader, build_dataloader,
)


def make_corpus(tmp_path):
    # 共 13 个 Token，context_length=4 时产生 3 个训练样本。
    with TokenBinWriter(tmp_path / "train", dtype="uint16") as writer:
        writer.append_document([0, 1, 2])
        writer.append_document([3, 4, 5, 6, 7])
        writer.append_document([8, 9, 10, 11, 12])
    return IndexedTokenCorpus(tmp_path / "train")


def make_dataset(tmp_path, shuffle=False):
    corpus = make_corpus(tmp_path)
    index_dir = tmp_path / "indices"
    build_and_save_indices(corpus, index_dir, 4, shuffle=shuffle)
    return GPTDataset(corpus, index_dir, 4)


def test_binary_writer_and_indexed_corpus(tmp_path):
    corpus = make_corpus(tmp_path)
    meta = json.loads((tmp_path / "train.meta.json").read_text())
    assert meta["dtype"] == "uint16"
    assert meta["num_tokens"] == corpus.num_tokens == 13
    assert meta["num_documents"] == len(corpus) == 3
    assert (tmp_path / "train.bin").stat().st_size == 13 * 2
    assert isinstance(corpus.tokens, np.memmap)
    assert corpus.offsets.tolist() == [0, 3, 8, 13]
    assert corpus.document_length(1) == 5
    assert corpus.get_document(1).tolist() == [3, 4, 5, 6, 7]


def test_three_indices(tmp_path):
    corpus = make_corpus(tmp_path)
    documents = build_document_index(3, shuffle=False)
    assert documents.tolist() == [0, 1, 2]
    assert build_sample_index(corpus, documents, 4).tolist() == [
        [0, 0], [1, 1], [2, 0], [2, 4],
    ]
    assert build_shuffle_index(3, shuffle=False).tolist() == [0, 1, 2]
    shuffled_samples = build_shuffle_index(3, seed=42)
    assert sorted(shuffled_samples) == [0, 1, 2]
    assert np.array_equal(shuffled_samples, build_shuffle_index(3, seed=42))


def test_dataset_next_token_prediction(tmp_path):
    dataset = make_dataset(tmp_path)
    assert len(dataset) == 3
    for i in range(len(dataset)):
        x, y = dataset[i]
        assert x.shape == y.shape == (4,)
        assert x.dtype == y.dtype == torch.long
        assert x.tolist() == list(range(i * 4, i * 4 + 4))
        assert y.tolist() == list(range(i * 4 + 1, i * 4 + 5))
    # 不能使用不同 context_length 打开同一份索引。
    with pytest.raises(ValueError, match="context_length"):
        GPTDataset(dataset.corpus, dataset.index_dir, 3)


def test_shuffled_dataset_and_memmap_restore(tmp_path):
    dataset = make_dataset(tmp_path, shuffle=True)
    # 根据文档顺序构造参考 Token 流，检查 Shuffle Index 确实被使用。
    stream = [token for doc in dataset.document_idx
              for token in dataset.corpus.get_document(int(doc)).tolist()]
    restored = pickle.loads(pickle.dumps(dataset))
    assert isinstance(restored.corpus.tokens, np.memmap)
    assert isinstance(restored.sample_idx, np.memmap)
    for i, sample_id in enumerate(dataset.shuffle_idx):
        start = int(sample_id) * 4
        x, y = restored[i]
        assert x.tolist() == stream[start:start + 4]
        assert y.tolist() == stream[start + 1:start + 5]


def test_finite_dataloader(tmp_path):
    dataset = make_dataset(tmp_path)
    batches = list(build_dataloader(dataset, batch_size=2))
    assert [x.shape[0] for x, _ in batches] == [2, 1]
    assert batches[0][0].tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert len(list(build_dataloader(dataset, batch_size=2, drop_last=True))) == 1


def test_infinite_cyclic_batch_sampler(tmp_path):
    sampler = InfiniteCyclicBatchSampler(num_samples=3, batch_size=2)
    assert list(islice(sampler, 3)) == [[0, 1], [2, 0], [1, 2]]
    sampler.start_position = 4
    assert next(iter(sampler)) == [1, 2]
    with pytest.raises(ValueError, match="global micro-batch"):
        InfiniteCyclicBatchSampler(2, 5)

    dataset = make_dataset(tmp_path)
    loader = build_cyclic_dataloader(dataset, batch_size=2)
    rng_before = torch.get_rng_state()
    batches = list(islice(loader, 3))
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert [x[:, 0].tolist() for x, _ in batches] == [[0, 4], [8, 0], [4, 8]]
    assert all(x.shape == y.shape == (2, 4) for x, y in batches)


# 7. 数据准备：验证分批编码、空文档过滤、标签和文档边界。
def test_document_encoding():
    from Step02_data.data01_preparation import encode_documents, encode_split_documents

    class TinyTokenizer:
        # 用 UTF-8 bytes 作为可预测的 Token IDs，独立于真实 BPE。
        def encode_ordinary(self, text):
            return list(text.encode("utf-8"))

        def encode_batch(self, texts, num_threads=8):
            return [self.encode_ordinary(text) for text in texts]

    tokenizer = TinyTokenizer()
    bos = 256
    assert list(encode_documents(["a", "", "b", "c"], tokenizer, bos,
                                 batch_size=2)) == [
        [bos, 97], [bos, 98], [bos, 99],
    ]
    documents = [("train", "a"), ("val", "b"), ("train", ""), ("train", "c")]
    assert list(encode_split_documents(documents, tokenizer, bos,
                                       batch_size=2)) == [
        ("train", [bos, 97]), ("val", [bos, 98]), ("train", [bos, 99]),
    ]


# 8. 二进制数据类型：覆盖 uint16 和 uint32 的最大合法 ID。
@pytest.mark.parametrize("dtype, token_id, itemsize", [
    ("uint16", 65535, 2), ("uint32", 4294967295, 4),
])
def test_token_dtype_boundary(tmp_path, dtype, token_id, itemsize):
    prefix = tmp_path / "train"
    with TokenBinWriter(prefix, dtype=dtype) as writer:
        writer.append_document([0, token_id])
        writer.append_document([])
    corpus = IndexedTokenCorpus(prefix)
    assert corpus.get_document(0).tolist() == [0, token_id]
    assert len(corpus) == 1
    assert (tmp_path / "train.bin").stat().st_size == 2 * itemsize


# 9. 写入失败：非法 Token 不应静默溢出，也不应留下不完整产物。
def test_writer_invalid_token_cleanup(tmp_path):
    for token_ids in ([-1], [65536], [1.5]):
        prefix = tmp_path / "train"
        with pytest.raises(ValueError):
            with TokenBinWriter(prefix, dtype="uint16") as writer:
                writer.append_document([1, 2])
                writer.append_document(token_ids)
        assert not (tmp_path / "train.bin").exists()
        assert not (tmp_path / "train.offsets.bin").exists()
        assert not (tmp_path / "train.meta.json").exists()


# 10. 样本长度边界：T 个 Token 不足，T+1 个 Token 恰好产生一个样本。
def test_sample_length_boundary(tmp_path):
    for count in (4, 5):
        prefix = tmp_path / f"tokens_{count}"
        with TokenBinWriter(prefix, dtype="uint16") as writer:
            writer.append_document(list(range(count)))
        corpus = IndexedTokenCorpus(prefix)
        documents = build_document_index(1, shuffle=False)
        if count == 4:
            with pytest.raises(ValueError):
                build_sample_index(corpus, documents, 4)
        else:
            assert build_sample_index(corpus, documents, 4).tolist() == [[0, 0], [0, 4]]


# 11. 实际启动两个 Worker，比较单进程和多进程输出。
def test_multiprocess_dataloader(tmp_path):
    dataset = make_dataset(tmp_path, shuffle=True)
    expected = list(build_dataloader(dataset, batch_size=2, num_workers=0))
    actual = list(build_dataloader(dataset, batch_size=2, num_workers=2))
    assert len(actual) == len(expected)
    for (x, y), (expected_x, expected_y) in zip(actual, expected):
        assert torch.equal(x, expected_x)
        assert torch.equal(y, expected_y)


def test_indexed_corpus_rejects_invalid_offsets(tmp_path):
    cases = (
        ([1, 3, 8, 13], "起止位置"),
        ([0, 3, 8, 12], "起止位置"),
        ([0, 3, 3, 13], "严格递增"),
    )
    for i, (offsets, message) in enumerate(cases):
        prefix = tmp_path / f"invalid_{i}"
        with TokenBinWriter(prefix, dtype="uint16") as writer:
            writer.append_document([0, 1, 2])
            writer.append_document([3, 4, 5, 6, 7])
            writer.append_document([8, 9, 10, 11, 12])
        np.asarray(offsets, dtype="<u8").tofile(f"{prefix}.offsets.bin")
        with pytest.raises(ValueError, match=message):
            IndexedTokenCorpus(prefix)


def test_indexed_corpus_checks_empty_token_file_size(tmp_path):
    prefix = tmp_path / "empty"
    with TokenBinWriter(prefix, dtype="uint16"):
        pass
    (tmp_path / "empty.bin").write_bytes(b"\x00\x00")
    with pytest.raises(ValueError, match="Token 文件大小"):
        IndexedTokenCorpus(prefix)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_finite_dataloader_does_not_change_global_rng(tmp_path, num_workers):
    dataset = make_dataset(tmp_path)
    torch.manual_seed(1234)
    before = torch.get_rng_state().clone()
    batches = list(build_dataloader(dataset, batch_size=2, num_workers=num_workers))
    assert batches
    assert torch.equal(torch.get_rng_state(), before)


def test_indexed_corpus_accepts_empty_files(tmp_path):
    prefix = tmp_path / "empty"
    with TokenBinWriter(prefix, dtype="uint16"):
        pass
    corpus = IndexedTokenCorpus(prefix)
    assert len(corpus) == corpus.num_tokens == 0
    assert corpus.offsets.tolist() == [0]
    assert corpus.tokens.size == 0


def test_indexed_corpus_checks_offsets_file_size(tmp_path):
    prefix = tmp_path / "truncated_offsets"
    with TokenBinWriter(prefix, dtype="uint16") as writer:
        writer.append_document([1, 2, 3])
    offsets_path = tmp_path / "truncated_offsets.offsets.bin"
    offsets_path.write_bytes(offsets_path.read_bytes()[:-8])
    with pytest.raises(ValueError, match="Offsets 文件大小"):
        IndexedTokenCorpus(prefix)


@pytest.mark.parametrize(("config_values", "message"), [
    ({"context_length": 0}, "context_length"),
    ({"train_limit": 0}, "train_limit"),
    ({"val_limit": -1}, "val_limit"),
    ({"encoding_workers": 0}, "Encoding"),
    ({"encoding_threads": 0}, "Encoding"),
    ({"encode_batch_size": 0}, "Encoding"),
])
def test_prepare_dataset_validates_config_before_creating_output(tmp_path, config_values, message):
    from Step00_corpus.corpus00_config import ResolvedSources
    from Step02_data.data07_prepare_dataset import DataConfig
    from Step02_data.data07_prepare_dataset import prepare_dataset

    sources = ResolvedSources((), (), "text", "<|endoftext|>", 0.1, 42)
    output = tmp_path / "must_not_exist"
    config = DataConfig(output_dir=output, **config_values)
    with pytest.raises(ValueError, match=message):
        prepare_dataset(config, sources=sources)
    assert not output.exists()


def test_parallel_encoding_requires_explicit_splits(tmp_path):
    from Step00_corpus.corpus00_config import ResolvedSources
    from Step02_data.data07_prepare_dataset import DataConfig
    from Step02_data.data07_prepare_dataset import prepare_dataset

    sources = ResolvedSources((tmp_path / "train.jsonl",), None, "text", "<|endoftext|>", 0.1, 42)
    output = tmp_path / "must_not_exist"
    config = DataConfig(output_dir=output, encoding_workers=2)
    with pytest.raises(ValueError, match="explicit train/validation"):
        prepare_dataset(config, sources=sources)
    assert not output.exists()


# 以下集成测试使用本地人工文本和真实 Tokenizer，不下载网络语料。
@pytest.fixture
def local_pipeline(tmp_path):
    pytest.importorskip("tiktoken")
    from Step00_corpus.corpus00_config import SourceConfig
    from Step00_corpus.corpus01_sources import resolve_sources
    from Step01_tokenizer.tokenizer04_train_tokenizer import TokenizerConfig
    from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
    from Step02_data.data07_prepare_dataset import DataConfig

    train_texts = ["hello world " * 20, "你好，世界 " * 20]
    val_texts = ["validation text " * 20]
    train_file = tmp_path / "train.txt"
    val_file = tmp_path / "val.txt"
    train_file.write_text("<|endoftext|>".join(train_texts), encoding="utf-8")
    val_file.write_text("<|endoftext|>".join(val_texts), encoding="utf-8")
    sources = resolve_sources(SourceConfig(
        train_source=train_file, val_source=val_file,
    ))
    tokenizer_path = tmp_path / "tokenizer.json"
    train_tokenizer(TokenizerConfig(vocab_size=280), train_texts, tokenizer_path)
    config = DataConfig(context_length=8, output_dir=tmp_path / "data" / "v001",
                        tokenizer_path=tokenizer_path)
    return config, sources, train_texts, val_texts


# 12. 完整数据准备：检查真实编码、划分、BOS、指纹以及验证集顺序。
def test_prepare_dataset_and_tokenizer_identity(local_pipeline):
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step02_data.data07_prepare_dataset import prepare_dataset

    config, sources, train_texts, val_texts = local_pipeline
    prepare_dataset(config, sources=sources)
    output_dir = config.output_dir
    assert (output_dir / "_SUCCESS").is_file()
    tokenizer = ByteLevelBPETokenizer.load(config.tokenizer_path)
    fingerprint = hashlib.sha256(config.tokenizer_path.read_bytes()).hexdigest()
    bos = tokenizer.encode_special("<|bos|>")
    for split, texts in [("train", train_texts), ("val", val_texts)]:
        corpus = IndexedTokenCorpus(output_dir / split)
        assert len(corpus) == len(texts)
        for i, text in enumerate(texts):
            assert corpus.get_document(i).tolist() == [bos] + tokenizer.encode_ordinary(text)
        meta = json.loads((output_dir / f"{split}.meta.json").read_text(encoding="utf-8"))
        assert meta["tokenizer_sha256"] == fingerprint
        assert meta["dtype"] == "uint16"
        dataset = GPTDataset(corpus, output_dir / "indices", 8, prefix=split)
        assert len(dataset) > 0
        x, y = dataset[0]
        assert x.shape == y.shape == (8,)
        assert torch.equal(x[1:], y[:-1])
        if split == "val":
            assert dataset.shuffle_idx.tolist() == list(range(len(dataset)))


# 13. 已发布的数据版本不可覆盖，新版本可独立构建。
def test_dataset_version_immutability(local_pipeline):
    from Step02_data.data07_prepare_dataset import prepare_dataset

    config, sources, _, _ = local_pipeline
    prepare_dataset(config, sources=sources)
    original = {p.relative_to(config.output_dir): p.read_bytes()
                for p in config.output_dir.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        prepare_dataset(config, sources=sources)
    newer = replace(config, output_dir=config.output_dir.with_name("v002"))
    prepare_dataset(newer, sources=sources)
    assert (newer.output_dir / "_SUCCESS").is_file()
    current = {p.relative_to(config.output_dir): p.read_bytes()
               for p in config.output_dir.rglob("*") if p.is_file()}
    assert current == original


# 14. 训练语料不足不得发布；验证语料不足则允许跳过验证索引。
def test_insufficient_split_and_success_marker(local_pipeline):
    from Step02_data.data07_prepare_dataset import prepare_dataset

    config, sources, _, _ = local_pipeline
    failed = replace(config, context_length=100000)
    with pytest.raises(ValueError):
        prepare_dataset(failed, sources=sources)
    assert not (failed.output_dir / "_SUCCESS").exists()

    short_val = replace(config, val_limit=0, output_dir=config.output_dir.with_name("v002"))
    prepare_dataset(short_val, sources=sources)
    assert (short_val.output_dir / "_SUCCESS").is_file()
    assert (short_val.output_dir / "indices" / "train_sample_idx.npy").is_file()
    assert not (short_val.output_dir / "indices" / "val_sample_idx.npy").exists()
    val_corpus = IndexedTokenCorpus(short_val.output_dir / "val")
    assert val_corpus.num_tokens == len(val_corpus) == 0


@pytest.mark.parametrize("sample_id", [-2, -1, 3, 4])
def test_corrupt_shuffle_sample_id(tmp_path, sample_id):
    dataset = make_dataset(tmp_path)
    path = dataset.index_dir / "train_shuffle_idx.npy"
    indices = dataset.shuffle_idx.copy()
    corpus, index_dir = dataset.corpus, dataset.index_dir
    del dataset
    indices[0] = sample_id
    np.save(path, indices)
    with pytest.raises(IndexError, match="Shuffle Index"):
        GPTDataset(corpus, index_dir, 4)[0]


@pytest.mark.parametrize("start_doc,end_doc", [(-1, -1), (-1, 0), (0, -1), (2, 1), (0, 3), (3, 3)])
def test_corrupt_sample_document_positions(tmp_path, start_doc, end_doc):
    dataset = make_dataset(tmp_path)
    path = dataset.index_dir / "train_sample_idx.npy"
    indices = dataset.sample_idx.copy()
    corpus, index_dir = dataset.corpus, dataset.index_dir
    del dataset
    # With (-1,-1), the old reader silently returned the last document.
    indices[0] = [start_doc, 0]
    indices[1] = [end_doc, 4]
    np.save(path, indices)
    with pytest.raises(IndexError, match="Sample Index"):
        GPTDataset(corpus, index_dir, 4)[0]


@pytest.mark.parametrize("name", ["document", "sample", "shuffle"])
@pytest.mark.parametrize("invalid", ["float", "shape"])
def test_corrupt_index_header(tmp_path, name, invalid):
    dataset = make_dataset(tmp_path)
    path = dataset.index_dir / f"train_{name}_idx.npy"
    indices = np.array(getattr(dataset, f"{name}_idx"))
    corpus, index_dir = dataset.corpus, dataset.index_dir
    del dataset
    if invalid == "float":
        indices = indices.astype(np.float64) + 0.5
    else:
        indices = indices[..., None]
    np.save(path, indices)
    with pytest.raises(ValueError, match="Index"):
        GPTDataset(corpus, index_dir, 4)
