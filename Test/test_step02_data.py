"""Step02 独立验收：直接使用人工 Token IDs，不依赖 Corpus 或 Tokenizer。"""

import json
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
    assert corpus.get_document_slice(1, 1, 3).tolist() == [4, 5]


def test_three_indices(tmp_path):
    corpus = make_corpus(tmp_path)
    documents = build_document_index(3, shuffle=False)
    assert documents.tolist() == [0, 1, 2]
    assert build_sample_index(corpus, documents, 4).tolist() == [
        [0, 0], [1, 1], [2, 0], [2, 4],
    ]
    assert build_shuffle_index(3, shuffle=False).tolist() == [0, 1, 2]
    shuffled_docs = build_document_index(3, num_epochs=2, seed=42)
    assert sorted(shuffled_docs[:3]) == sorted(shuffled_docs[3:]) == [0, 1, 2]
    assert np.array_equal(shuffled_docs, build_document_index(3, num_epochs=2, seed=42))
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
    assert next(iter(InfiniteCyclicBatchSampler(2, 5))) == [0, 1, 0, 1, 0]

    dataset = make_dataset(tmp_path)
    loader = build_cyclic_dataloader(dataset, batch_size=2)
    rng_before = torch.get_rng_state()
    batches = list(islice(loader, 3))
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert [x[:, 0].tolist() for x, _ in batches] == [[0, 4], [8, 0], [4, 8]]
    assert all(x.shape == y.shape == (2, 4) for x, y in batches)
