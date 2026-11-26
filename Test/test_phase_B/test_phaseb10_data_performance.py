"""B07：HF 下载分流与向量化数据路径；不依赖网络或真实 BPE。"""
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from Step00_corpus import corpus01_sources as sources
from Step00_corpus.corpus00_config import SourceConfig
from Step02_data.data02_binary_writer import TokenBinWriter
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data04_index_builder import build_sample_index, build_and_save_indices
from Step02_data.data05_get_dataset import GPTDataset
from Workflows.Phase_B_Base_Model_Scaling.workflow05_prepare_experiment_data import mutable_hf_urls


SHA = 'a' * 40
HF = f'hf://datasets/org/repo@{SHA}/nested/train.jsonl'


def test_hf_resolution_and_reader(tmp_path, monkeypatch):
    def fake_download(**kwargs):
        path = Path(kwargs['local_dir']) / kwargs['filename']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"text":"hello"}\n', encoding='utf-8')
        return str(path)

    hub = Mock(side_effect=fake_download)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=hub))
    http = Mock(side_effect=AssertionError('HF should not use HTTP downloader'))
    monkeypatch.setattr(sources, 'download_file', http)
    config = SourceConfig(train_source=HF, download_dir=tmp_path, use_manifest=False, val_ratio=0)
    resolved = sources.resolve_sources(config)
    assert list(sources.labeled_documents(sources=resolved)) == [('train', 'hello')]
    kwargs = hub.call_args.kwargs
    assert kwargs['repo_id'] == 'org/repo'
    assert kwargs['repo_type'] == 'dataset'
    assert kwargs['revision'] == SHA
    assert kwargs['filename'] == 'nested/train.jsonl'
    assert resolved.train_files[0].suffix == '.jsonl'
    assert not mutable_hf_urls(config)
    assert sources.get_source_files(HF, storage_dir=tmp_path/'train')[0] == resolved.train_files[0]
    other = sources.get_source_files(HF.replace(SHA, 'b'*40), storage_dir=tmp_path/'train')[0]
    assert other != resolved.train_files[0]
    http.assert_not_called()


@pytest.mark.parametrize('bad', [HF.replace(SHA, 'main'), HF.replace(SHA, 'a'*39),
                                 HF.replace('nested/', '../'), HF+'?x=1'])
def test_hf_requires_pinned_revision_and_valid_path(bad):
    with pytest.raises(ValueError):
        sources.parse_hf_source(bad)
    assert mutable_hf_urls(SourceConfig(train_source=bad)) == [bad]


def test_http_unchanged(tmp_path, monkeypatch):
    path = tmp_path/'train.jsonl'
    download = Mock(return_value=path)
    monkeypatch.setattr(sources, 'download_file', download)
    url = 'https://huggingface.co/datasets/org/repo/resolve/main/train.jsonl'
    assert sources.get_source_files(url, storage_dir=tmp_path) == [path]
    download.assert_called_once_with(url, tmp_path, filename=None)
    assert mutable_hf_urls(SourceConfig(train_source=url)) == [url]


def test_hf_missing_dependency(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'huggingface_hub', None)
    with pytest.raises(ImportError, match='uv run --with'):
        sources.get_source_files(HF, storage_dir=tmp_path)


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
