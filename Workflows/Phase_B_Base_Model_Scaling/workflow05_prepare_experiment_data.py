"""统一准备语料、训练 Tokenizer、构建 Dataset，并记录数据来源和审计证据。"""
import argparse
from contextlib import closing
import hashlib
import json
import re
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from Experiment_Settings.config_loader.config_loader import load_experiment, build_model_config
from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import resolve_sources, labeled_documents, get_source_files, parse_hf_source
from Step00_corpus.corpus02_reader import iter_documents


def file_identity(path):
    path = Path(path).resolve()
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest}


def _source_items(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def mutable_hf_urls(config):
    """HTTP HF URL 与 hf:// 均需固定 commit；无效 hf:// 不允许正式训练。"""
    values = _source_items(config.train_source) + _source_items(config.val_source)
    mutable = []
    for value in values:
        url = str(value)
        if url.startswith('hf://'):
            try:
                parse_hf_source(url)
            except ValueError:
                mutable.append(url)
        elif 'huggingface.co/' in url and not re.search(r'/resolve/[0-9a-fA-F]{40}/', url):
            mutable.append(url)
    return mutable


def audit_corpus(sources, *, train_limit=None, val_limit=None, benchmark_files=(), workers=1, cache_dir=None):
    """审计实际送入准备流程的文档；SQLite 避免全部哈希常驻内存。只检查精确全文重复。"""
    if sources.val_files is not None and train_limit is None and val_limit is None and (workers > 1 or cache_dir is not None):
        from Step00_corpus.corpus04_parallel_audit import parallel_audit
        return parallel_audit(sources, benchmark_files, workers=workers, cache_dir=cache_dir)
    counts = {split: dict(documents=0, characters=0, utf8_bytes=0, whitespace_only=0,
                          min_chars=None, max_chars=0, duplicate_documents=0)
              for split in ('train', 'val', 'benchmark')}
    with TemporaryDirectory(prefix='corpus_audit_') as temp:
        with closing(sqlite3.connect(Path(temp) / 'hashes.sqlite')) as db:
            db.execute('CREATE TABLE docs (split TEXT, digest BLOB, PRIMARY KEY(split,digest)) WITHOUT ROWID')
            def record(split, text):
                info = counts[split]
                length = len(text)
                raw = text.encode('utf-8')
                info['documents'] += 1
                info['characters'] += length
                info['utf8_bytes'] += len(raw)
                info['whitespace_only'] += int(not text.strip())
                info['min_chars'] = length if info['min_chars'] is None else min(info['min_chars'], length)
                info['max_chars'] = max(info['max_chars'], length)
                cursor = db.execute('INSERT OR IGNORE INTO docs VALUES (?,?)', (split, hashlib.sha256(raw).digest()))
                info['duplicate_documents'] += int(cursor.rowcount == 0)
            for split, text in labeled_documents(train_limit, val_limit, sources=sources):
                record(split, text)
            for text in iter_documents(list(benchmark_files), text_column=sources.text_column,
                                       delimiter=sources.txt_delimiter):
                record('benchmark', text)
            def overlap(left, right):
                return db.execute('SELECT count(*) FROM docs a JOIN docs b ON a.digest=b.digest '
                                  'WHERE a.split=? AND b.split=?', (left, right)).fetchone()[0]
            return dict(splits=counts, train_val_overlap=overlap('train','val'),
                        train_benchmark_overlap=overlap('train','benchmark'),
                        val_benchmark_overlap=overlap('val','benchmark'),
                        benchmark_checked=bool(benchmark_files),
                        scope='exact UTF-8 document hashes; reader-filtered documents; no near-duplicate or substring detection')


def prepare_experiment_data(config_path, prepared_dir, *, existing_tokenizer=None, audit_workers=1, encoding_workers=1, encoding_threads=8, shard_cache_dir=None):
    # 数据准备只由一个协调器执行，可使用内部 CPU workers；不在 torchrun 中重复执行。
    import os
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Prepare data once before torchrun.')
    if min(audit_workers, encoding_workers, encoding_threads) < 1:
        raise ValueError("Worker and thread counts must be positive")
    cache = Path(shard_cache_dir).resolve() if shard_cache_dir is not None else None
    settings = load_experiment(config_path)
    model = build_model_config(settings)
    prep = settings.get('preparation', {})
    source_values = {'use_manifest': False, **prep.get('source', {})}
    if not source_values.get('train_source') or source_values['use_manifest']:
        raise ValueError('Specify preparation.source.train_source explicitly and use_manifest=false.')
    source = SourceConfig(**source_values)
    tok = prep.get('tokenizer', {})
    if 'vocab_size' in tok:
        raise ValueError('Tokenizer vocabulary size comes from model.vocab_size only.')
    for name in ('max_chars', 'doc_cap'):
        if type(tok.get(name)) is not int or tok[name] <= 0:
            raise ValueError(f'preparation.tokenizer.{name} must be a positive integer.')
    limits = {name: prep.get(name) for name in ('train_limit','val_limit')}
    for name, value in limits.items():
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f'{name} must be a positive integer or null.')
    root = Path(prepared_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    sources = resolve_sources(source)
    benchmark_sources = prep.get('benchmark_sources', [])
    if not isinstance(benchmark_sources, list):
        raise ValueError('benchmark_sources must be a list.')
    benchmark_files = tuple(path for item in benchmark_sources
                            for path in get_source_files(item, storage_dir=Path(source.download_dir)/'benchmark'))
    paths = list(dict.fromkeys([*sources.train_files, *(sources.val_files or ()), *benchmark_files]))
    before = [file_identity(p) for p in paths]
    audit = audit_corpus(sources, **limits, benchmark_files=benchmark_files, workers=audit_workers,
                         cache_dir=None if cache is None else cache/'audit')
    provenance = dict(source_config=source_values, resolved_train_files=[str(p) for p in sources.train_files],
                      resolved_val_files=None if sources.val_files is None else [str(p) for p in sources.val_files],
                      resolved_benchmark_files=[str(p.resolve()) for p in benchmark_files],
                      mutable_hf_urls=mutable_hf_urls(source) + mutable_hf_urls(SourceConfig(train_source=benchmark_sources)), files=before)
    provenance['parallel_preparation'] = dict(audit_workers=audit_workers, encoding_workers=encoding_workers,
                                              encoding_threads=encoding_threads, shard_cache_enabled=cache is not None,
                                              explicit_unlimited_splits=sources.val_files is not None and all(v is None for v in limits.values()))
    (root/'corpus_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    (root/'source_manifest.json').write_text(json.dumps(provenance, indent=2, default=str), encoding='utf-8')
    if audit['train_val_overlap'] or audit['train_benchmark_overlap']:
        raise ValueError('Exact train/validation or train/benchmark overlap; inspect corpus_audit.json.')
    if not audit['splits']['train']['documents']:
        raise ValueError('No training documents.')
    # 重用原有模块；小语料无法填满目标词表时显式停止，不悄悄改模型结构。
    from Step01_tokenizer.tokenizer00_config import TokenizerConfig
    from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
    from Step02_data.data00_config import DataConfig
    from Step02_data.data07_prepare_dataset import prepare_dataset
    from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
    import numpy as np
    tokenizer_path = root/'tokenizer.json'
    if existing_tokenizer is None:
        documents = (text for split, text in labeled_documents(**limits, sources=sources) if split == 'train')
        tokenizer = train_tokenizer(TokenizerConfig(vocab_size=model.vocab_size, **tok), documents, tokenizer_path)
    else:
        # 正式数据准备可复用已经验收的词表；调用者负责训练来源及抽样证据。
        from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
        raw = Path(existing_tokenizer).read_bytes()
        tokenizer_path.write_bytes(raw)
        tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
        provenance['reused_tokenizer'] = {'path': str(Path(existing_tokenizer).resolve()),
                                          'sha256': hashlib.sha256(raw).hexdigest()}
        (root/'source_manifest.json').write_text(json.dumps(provenance, indent=2, default=str), encoding='utf-8')
    if len(tokenizer.vocab) != model.vocab_size:
        raise ValueError(f'Tokenizer produced {len(tokenizer.vocab)} tokens, expected {model.vocab_size}; increase corpus or change candidate config.')
    dataset = root/'dataset'
    prepare_dataset(DataConfig(context_length=model.context_length, output_dir=dataset,
                               tokenizer_path=tokenizer_path, num_workers=encoding_workers, num_threads=encoding_threads,
                               shard_cache_dir=None if cache is None else cache/'encoding', **limits), sources=sources)
    if [file_identity(p) for p in paths] != before:
        raise ValueError('Source files changed during preparation; use a new preparation directory.')
    stats = {}
    for split in ('train','val'):
        corpus = IndexedTokenCorpus(dataset/split)
        idx = dataset/'indices'/f'{split}_shuffle_idx.npy'
        samples = len(np.load(idx, mmap_mode='r')) if idx.is_file() else 0
        stats[split] = dict(documents=corpus.num_documents, tokens=corpus.num_tokens,
                            samples=samples, usable_tokens=samples*model.context_length)
    if settings.get('data', {}).get('use_validation', True) and not stats['val']['samples']:
        raise ValueError('Validation requested but no usable validation samples.')
    from Step04_training_pipeline.pipeline05_checkpoint import dataset_fingerprint, tokenizer_fingerprint
    include_validation = bool(settings.get('data', {}).get('use_validation', True) and stats['val']['samples'])
    stats['fingerprint_includes_validation'] = include_validation
    stats['dataset_sha256'] = dataset_fingerprint(dataset, include_validation=include_validation)
    stats['tokenizer_sha256'] = tokenizer_fingerprint(tokenizer_path)
    (root/'dataset_stats.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    settings['data'] = {**settings.get('data', {}), 'corpus_dir': str(dataset), 'tokenizer_path': str(tokenizer_path), 'preparation_dir': str(root)}
    prepared_config = root/'prepared_experiment.yaml'
    prepared_config.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding='utf-8')
    (root/'_SUCCESS').touch()
    return prepared_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--prepared-dir', required=True)
    parser.add_argument('--existing-tokenizer', help='Reuse a frozen tokenizer; caller must verify its training provenance.')
    parser.add_argument('--audit-workers', type=int, default=1)
    parser.add_argument('--encoding-workers', type=int, default=1)
    parser.add_argument('--encoding-threads', type=int, default=8)
    parser.add_argument('--shard-cache-dir', help='Stable cache directory owned by this preparation job.')
    args = parser.parse_args(argv)
    print(prepare_experiment_data(args.config, args.prepared_dir, existing_tokenizer=args.existing_tokenizer,
                                  audit_workers=args.audit_workers, encoding_workers=args.encoding_workers,
                                  encoding_threads=args.encoding_threads, shard_cache_dir=args.shard_cache_dir))


if __name__ == '__main__':
    main()
