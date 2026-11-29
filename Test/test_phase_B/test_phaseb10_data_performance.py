"""B07：HF 下载分流与向量化数据路径；不依赖网络或真实 BPE。"""
from pathlib import Path

import numpy as np
import pytest
import torch

from Step02_data.data02_binary_writer import TokenBinWriter
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data04_index_builder import build_sample_index, build_and_save_indices
from Step02_data.data05_get_dataset import GPTDataset


# 独立的旧算法参考：逐文档、逐边界扫描。
def reference_index(corpus, document_index, context):
    lengths = [corpus.document_length(int(i)) for i in document_index]
    count = (sum(lengths)-1)//context
    if count <= 0:
        raise ValueError('insufficient')
    result = []
    doc, start = 0, 0
    for position in range(0, (count+1)*context, context):
        while position >= start + lengths[doc]:
            start += lengths[doc]
            doc += 1
        result.append((doc, position-start))
    return np.asarray(result, dtype=np.int64)


@pytest.mark.parametrize('dtype, maximum', [('uint16', 65535), ('uint32', 4294967295)])
def test_vectorized_index_and_samples(tmp_path, dtype, maximum):
    rng = np.random.default_rng(123)
    docs = [[maximum], [0, 1, 2], [3, 4, 5, 6]]
    docs += [rng.integers(0, maximum+1, size=int(n), dtype=np.int64).tolist()
             for n in rng.integers(1, 25, size=30)]
    with TokenBinWriter(tmp_path/'train', dtype=dtype) as writer:
        for doc in docs:
            writer.append_document(doc)
    corpus = IndexedTokenCorpus(tmp_path/'train')
    for context in (1, 4, 17, 64):
        for epochs, shuffle in ((1, False), (2, True)):
            index_dir = tmp_path/f'idx_{context}_{epochs}'
            build_and_save_indices(corpus, index_dir, context, num_epochs=epochs, shuffle=shuffle)
            dataset = GPTDataset(corpus, index_dir, context)
            old = reference_index(corpus, dataset.document_idx, context)
            assert np.array_equal(dataset.sample_idx, old)
            assert dataset.sample_idx.tobytes() == old.tobytes()
            stream = [token for doc_id in dataset.document_idx for token in docs[int(doc_id)]]
            for i, sample in enumerate(dataset.shuffle_idx):
                start = int(sample)*context
                x, y = dataset[i]
                assert x.dtype == y.dtype == torch.long
                assert x.tolist() == stream[start:start+context]
                assert y.tolist() == stream[start+1:start+context+1]
            # Tensor 写入不应修改只读 corpus，也不影响再次读取同一样本。
            x, _ = dataset[0]
            original = x.clone()
            x[0] = -1
            assert torch.equal(dataset[0][0], original)
    with pytest.raises(IndexError):
        build_sample_index(corpus, np.array([-1]), 1)
    with pytest.raises(IndexError):
        build_sample_index(corpus, np.array([len(corpus)]), 1)


def test_sample_index_vectorization_block_boundary():
    class LargeCorpus:
        offsets = np.array([0, 1_000_002], dtype=np.uint64)

        def __len__(self):
            return 1

    index = build_sample_index(LargeCorpus(), np.array([0]), 1)
    assert index.shape == (1_000_002, 2)
    assert index[999_999:1_000_002].tolist() == [[0, 999999], [0, 1000000], [0, 1000001]]
