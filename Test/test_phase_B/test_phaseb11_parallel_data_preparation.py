"""DP01–DP05：串行等价、固定顺序、缓存恢复和失败边界。无网络。"""
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest

from Step00_corpus.corpus00_config import ResolvedSources
from Step00_corpus.corpus04_parallel_audit import parallel_audit, parallel_scan_shards
from Step02_data.data02_binary_writer import TokenBinWriter
from Step02_data.data08_parallel_encoding import merge_encoded_shards
from Workflows.Phase_B_Base_Model_Scaling.workflow05_prepare_experiment_data import audit_corpus
from Workflows.Phase_B_Base_Model_Scaling.workflow08_prepare_formal_corpus import sample_files, fine_split, EVAL


def write_docs(path, texts):
    path.write_text(''.join(json.dumps({'text': t}, ensure_ascii=False)+'\n' for t in texts), encoding='utf-8')
    return path


@pytest.fixture
def sources(tmp_path):
    a = write_docs(tmp_path/'a.jsonl', ['hello world', '中文', 'duplicate', '  ', ''])
    b = write_docs(tmp_path/'b.jsonl', ['duplicate', 'second shard', 'hello world'])
    v = write_docs(tmp_path/'v.jsonl', ['hello world', 'validation only'])
    return ResolvedSources((b,a,b), (v,), 'text', '<|endoftext|>', .1, 42)


def test_audit_equivalence_and_resume(tmp_path, sources):
    benchmark = (write_docs(tmp_path/'test.jsonl', ['中文','validation only','中文']),)
    expected = audit_corpus(sources, benchmark_files=benchmark)
    cache = tmp_path/'cache'
    assert parallel_audit(sources, benchmark, workers=2, cache_dir=cache) == expected
    assert expected['splits']['train']['duplicate_documents'] == 5
    markers = {p:p.stat().st_mtime_ns for p in cache.glob('*/_SUCCESS')}
    assert markers
    assert parallel_audit(sources, benchmark, workers=2, cache_dir=cache) == expected
    assert {p:p.stat().st_mtime_ns for p in markers} == markers
    # 损坏产物必须重建。
    part = next(iter(markers)).parent
    (part/'hashes.bin').write_bytes(b'broken')
    assert parallel_audit(sources, benchmark, workers=2, cache_dir=cache) == expected
    # 原始文档变更，旧哈希不得复用。
    write_docs(sources.train_files[0], ['new source'])
    assert parallel_audit(sources, benchmark, workers=2, cache_dir=cache) == audit_corpus(sources, benchmark_files=benchmark)


def test_merge_bytes_and_empty_shard(tmp_path):
    docs = [[[1,2],[3]], [], [[4,5,6],[7,8]]]
    parts = []
    for i, group in enumerate(docs):
        part = tmp_path/str(i); parts.append(part)
        with TokenBinWriter(part/'tokens','uint16','fingerprint') as writer:
            for ids in group: writer.append_document(ids)
    with TokenBinWriter(tmp_path/'serial','uint16','fingerprint') as writer:
        for group in docs:
            for ids in group: writer.append_document(ids)
    merge_encoded_shards(parts,tmp_path/'parallel','uint16','fingerprint')
    for ext in ('.bin','.offsets.bin','.meta.json'):
        assert (tmp_path/('serial'+ext)).read_bytes() == (tmp_path/('parallel'+ext)).read_bytes()
    assert np.fromfile(tmp_path/'parallel.offsets.bin',dtype='<u8').tolist() == [0,2,3,6,8]


def test_sampling_order(tmp_path, sources):
    a=tmp_path/'serial'; b=tmp_path/'parallel'; a.mkdir(); b.mkdir()
    one=sample_files(sources.train_files,a,[5,15],20,workers=1)
    two=sample_files(sources.train_files,b,[5,15],20,workers=2)
    for budget in one: assert one[budget].read_bytes()==two[budget].read_bytes()


def test_fine_split_heldout_changed(tmp_path):
    # 真实 fine_split 固定240个 key；这里用极小 JSONL 文件模拟，不冒充真实 Parquet。
    paths = {f'shard_{i:05d}.parquet':write_docs(tmp_path/f'{i}.jsonl', ['train duplicate', f'only {i}']) for i in range(240)}
    for split,name in EVAL.items():
        paths[name] = write_docs(tmp_path/f'{split}.jsonl', ['train duplicate', f'{split} unique'])
    a=tmp_path/'s'; b=tmp_path/'p'; c=tmp_path/'changed'
    for p in (a,b,c): p.mkdir()
    _, first=fine_split(paths,a)
    _, second=fine_split(paths,b,workers=2,cache_dir=tmp_path/'audit')
    for split in first: assert first[split].read_bytes()==second[split].read_bytes()
    assert json.loads((a/'split_report.json').read_text())['eval_stats']==json.loads((b/'split_report.json').read_text())['eval_stats']
    write_docs(paths[EVAL['validation']], ['only 42','new validation'])
    _, third=fine_split(paths,c,workers=2,cache_dir=tmp_path/'audit')
    assert 'only 42' not in third['validation'].read_text()
    assert 'new validation' in third['validation'].read_text()


def test_scan_worker_failure(tmp_path):
    bad=tmp_path/'bad.jsonl'; bad.write_text('not json', encoding='utf-8')
    cache=tmp_path/'cache'; cache.mkdir()
    with pytest.raises(ValueError):
        list(parallel_scan_shards([bad],cache,workers=2))
    assert not list(cache.glob('*/_SUCCESS'))


def test_real_tokenizer_encoding_and_resume(tmp_path, sources):
    pytest.importorskip('tiktoken')
    from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
    from Step01_tokenizer.tokenizer00_config import TokenizerConfig
    from Step02_data.data00_config import DataConfig
    from Step02_data.data07_prepare_dataset import prepare_dataset
    from Step04_training_pipeline.pipeline05_checkpoint import dataset_fingerprint
    tok=tmp_path/'tokenizer.json'
    train_tokenizer(TokenizerConfig(vocab_size=280), ['hello world 中文 duplicate second shard']*20,tok)
    config=DataConfig(context_length=2, output_dir=tmp_path/'serial',tokenizer_path=tok)
    prepare_dataset(config,sources=sources)
    cache=tmp_path/'encoded'
    parallel=replace(config,output_dir=tmp_path/'parallel',encoding_workers=2,encoding_threads=2,shard_cache_dir=cache)
    prepare_dataset(parallel,sources=sources)
    def compare(other):
        left=Path(config.output_dir); right=Path(other.output_dir)
        assert dataset_fingerprint(left,True)==dataset_fingerprint(right,True)
        assert {p.relative_to(left):p.read_bytes() for p in left.rglob('*') if p.is_file()}=={p.relative_to(right):p.read_bytes() for p in right.rglob('*') if p.is_file()}
    compare(parallel)
    markers={p:p.stat().st_mtime_ns for p in cache.glob('*/_SUCCESS')}
    again=replace(parallel,output_dir=tmp_path/'again')
    prepare_dataset(again,sources=sources); compare(again)
    assert {p:p.stat().st_mtime_ns for p in markers}==markers
    part=next(iter(markers)).parent; (part/'tokens.bin').write_bytes(b'corrupt')
    repaired=replace(parallel,output_dir=tmp_path/'repaired')
    prepare_dataset(repaired,sources=sources); compare(repaired)
    train_tokenizer(TokenizerConfig(vocab_size=280), ['different tokenizer data abcdef']*20,tok)
    changed=replace(parallel,output_dir=tmp_path/'changed')
    prepare_dataset(changed,sources=sources)
    assert dataset_fingerprint(changed.output_dir,True)!=dataset_fingerprint(config.output_dir,True)
    assert len(list(cache.glob('*/_SUCCESS')))>len(markers)


def test_real_parquet_audit_and_encoding(tmp_path):
    pa=pytest.importorskip('pyarrow'); pq=pytest.importorskip('pyarrow.parquet')
    pytest.importorskip('tiktoken')
    from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
    from Step01_tokenizer.tokenizer00_config import TokenizerConfig
    from Step02_data.data00_config import DataConfig
    from Step02_data.data07_prepare_dataset import prepare_dataset
    from Step04_training_pipeline.pipeline05_checkpoint import dataset_fingerprint
    files=[]
    for i,texts in enumerate([['hello world','duplicate',None],['duplicate','中文', ''],['held out only']]):
        p=tmp_path/f'{i}.parquet'; pq.write_table(pa.table({'text':texts}),p); files.append(p)
    sources=ResolvedSources(tuple(files[:2]),tuple(files[2:]),'text','<|endoftext|>',.1,42)
    assert parallel_audit(sources,workers=2)==audit_corpus(sources)
    tok=tmp_path/'tok.json'; train_tokenizer(TokenizerConfig(vocab_size=280),['hello world duplicate 中文']*20,tok)
    cfg=DataConfig(context_length=2,output_dir=tmp_path/'serial',tokenizer_path=tok)
    prepare_dataset(cfg,sources=sources)
    p=replace(cfg,output_dir=tmp_path/'parallel',encoding_workers=2)
    prepare_dataset(p,sources=sources)
    assert dataset_fingerprint(cfg.output_dir,True)==dataset_fingerprint(p.output_dir,True)


def test_encoded_shard_cache_with_fake_encoder(tmp_path, monkeypatch):
    # 用纯 Python 假编码器测试实际缓存/写入路径；不代表 tiktoken 实测。
    from Step02_data import data08_parallel_encoding as enc
    class FakeTokenizer:
        def encode_special(self, token): return 256
        def encode_batch(self, texts, num_threads=8): return [list(t.encode('utf-8')) for t in texts]
    monkeypatch.setattr(enc, '_TOKENIZER', FakeTokenizer())
    source = write_docs(tmp_path/'source.jsonl', ['abc','中文',''])
    root = tmp_path/'cache'; root.mkdir()
    task = (source,'text','<|endoftext|>',root,'uint16','fake-fingerprint',2,1,['test-code'],0)
    part = enc.encode_shard(task)
    assert np.fromfile(part/'tokens.bin',dtype='<u2').tolist() == [256,97,98,99,256,*'中文'.encode('utf-8')]
    first = (part/'_SUCCESS').stat().st_mtime_ns
    assert enc.encode_shard(task)==part
    assert (part/'_SUCCESS').stat().st_mtime_ns==first
    (part/'tokens.bin').write_bytes(b'bad')
    assert enc.encode_shard(task)==part
    assert np.fromfile(part/'tokens.offsets.bin',dtype='<u8').tolist()==[0,4,11]
    write_docs(source,['new'])
    assert enc.encode_shard(task)!=part


def test_real_worker_failure_no_dataset_success(tmp_path, sources):
    pytest.importorskip('tiktoken')
    from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
    from Step01_tokenizer.tokenizer00_config import TokenizerConfig
    from Step02_data.data00_config import DataConfig
    from Step02_data.data07_prepare_dataset import prepare_dataset
    tok=tmp_path/'tok.json'
    train_tokenizer(TokenizerConfig(vocab_size=280),['hello world']*20,tok)
    bad=tmp_path/'bad.jsonl'; bad.write_text('bad json',encoding='utf-8')
    source=replace(sources,train_files=(sources.train_files[0],bad))
    config=DataConfig(context_length=2,output_dir=tmp_path/'out',tokenizer_path=tok,encoding_workers=2,shard_cache_dir=tmp_path/'cache')
    with pytest.raises(ValueError): prepare_dataset(config,sources=source)
    assert not (Path(config.output_dir)/'_SUCCESS').exists()
