"""分片级语料扫描：标准库进程池、临时哈希片段和全局审计。"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from itertools import batched, chain

from .corpus01_sources import labeled_documents
from .corpus02_reader import iter_documents
from .corpus05_shard_cache import build_shard, file_sha256, source_stamp


def ordered_map(function, tasks, workers, *, initializer=None, initargs=()):
    """结果按输入顺序返回；spawn 避免继承 Rust/Arrow 的线程池。"""
    if workers < 1:
        raise ValueError('workers must be positive')
    if workers == 1:
        if initializer:
            initializer(*initargs)
        yield from map(function, tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                 initializer=initializer, initargs=initargs) as pool:
            yield from pool.map(function, tasks)


def empty_counts():
    return dict(documents=0, characters=0, utf8_bytes=0, whitespace_only=0,
                min_chars=None, max_chars=0, duplicate_documents=0)


def scan_documents(root, groups, documents):
    """每个集合只暂存文档哈希和统计，聚合时再用 SQLite 查重。"""
    parts = {group: root / group for group in groups}
    counts = {group: empty_counts() for group in groups}
    with ExitStack() as stack:
        streams = {}
        for group, part in parts.items():
            part.mkdir()
            streams[group] = stack.enter_context((part / 'hashes.bin').open('wb'))
        for group, text in documents:
            info = counts[group]
            raw, length = text.encode('utf-8'), len(text)
            info['documents'] += 1
            info['characters'] += length
            info['utf8_bytes'] += len(raw)
            info['whitespace_only'] += int(not text.strip())
            info['min_chars'] = length if info['min_chars'] is None else min(info['min_chars'], length)
            info['max_chars'] = max(info['max_chars'], length)
            streams[group].write(hashlib.sha256(raw).digest())
    for group, part in parts.items():
        (part / 'stats.json').write_text(json.dumps(counts[group]), encoding='utf-8')
    return parts


def scan_shard(task):
    path, column, delimiter, root, index, code = task
    persistent = code is not None

    def build(folder):
        texts = iter_documents(path, text_column=column, delimiter=delimiter)
        scan_documents(folder, ("shard",), (("shard", text) for text in texts))

    shard = build_shard(root if persistent else root / str(index), path,
                        ("audit", column, delimiter, code), ("shard/hashes.bin", "shard/stats.json"),
                        build, persistent=persistent)
    return shard / "shard"


def parallel_scan_shards(paths, root, *, workers=1, text_column="text", delimiter="<|endoftext|>", cache_dir=None):
    code = None
    if cache_dir is not None:
        root = Path(cache_dir)
        root.mkdir(parents=True, exist_ok=True)
        here = Path(__file__)
        code = [file_sha256(file) for file in (here, here.with_name("corpus02_reader.py"))]
    tasks = [(p, text_column, delimiter, root, i, code) for i, p in enumerate(paths)]
    yield from ordered_map(scan_shard, tasks, workers)


def read_hashes(part):
    with (part/'hashes.bin').open('rb') as f:
        while chunk := f.read(32 * 8192):
            if len(chunk) % 32:
                raise ValueError('Invalid hash fragment')
            yield from (chunk[i:i+32] for i in range(0, len(chunk), 32))


def merge_audit_results(groups, parts, db_path, *, benchmark_checked):
    counts = {s: empty_counts() for s in ('train', 'val', 'benchmark')}
    with closing(sqlite3.connect(db_path)) as db:
        db.execute('CREATE TABLE docs (split TEXT, digest BLOB, PRIMARY KEY(split,digest)) WITHOUT ROWID')
        for split, part in zip(groups, parts, strict=True):
            info = counts[split]
            local = json.loads((part/'stats.json').read_text(encoding='utf-8'))
            for key in ('documents','characters','utf8_bytes','whitespace_only'):
                info[key] += local[key]
            if local['min_chars'] is not None:
                info['min_chars'] = local['min_chars'] if info['min_chars'] is None else min(info['min_chars'], local['min_chars'])
            info['max_chars'] = max(info['max_chars'], local['max_chars'])
            for batch in batched(read_hashes(part), 8192):
                db.executemany('INSERT OR IGNORE INTO docs VALUES (?,?)', ((split, d) for d in batch))
        for split, info in counts.items():
            unique = db.execute('SELECT COUNT(*) FROM docs WHERE split=?', (split,)).fetchone()[0]
            info['duplicate_documents'] = info['documents'] - unique
        def overlap(left, right):
            return db.execute('SELECT count(*) FROM docs a JOIN docs b ON a.digest=b.digest WHERE a.split=? AND b.split=?', (left, right)).fetchone()[0]
        return dict(splits=counts, train_val_overlap=overlap('train','val'),
                    train_benchmark_overlap=overlap('train','benchmark'), val_benchmark_overlap=overlap('val','benchmark'),
                    benchmark_checked=benchmark_checked,
                    scope='exact UTF-8 document hashes; reader-filtered documents; no near-duplicate or substring detection')


def audit_inputs(sources, train_limit, val_limit, benchmark_files):
    def stamp(paths):
        return [[str(Path(path).resolve()), *source_stamp(path)] for path in paths]

    return dict(train=stamp(sources.train_files), val=None if sources.val_files is None else stamp(sources.val_files),
                benchmark=stamp(benchmark_files), train_limit=train_limit, val_limit=val_limit,
                text_column=sources.text_column, delimiter=sources.txt_delimiter,
                seed=sources.seed, val_ratio=sources.val_ratio)


def audit_corpus(sources, *, train_limit=None, val_limit=None, benchmark_files=(), workers=1, cache_dir=None):
    """审计实际进入准备流程的文档。并行扫描仅用于已明确划分的完整文件。"""
    inputs = audit_inputs(sources, train_limit, val_limit, benchmark_files)
    reader = dict(text_column=sources.text_column, delimiter=sources.txt_delimiter)
    with TemporaryDirectory(prefix='corpus_audit_') as temp:
        root = Path(temp)
        if (workers > 1 or cache_dir is not None) and sources.val_files is not None and train_limit is None and val_limit is None:
            paths = (*sources.train_files, *sources.val_files, *benchmark_files)
            groups = (['train'] * len(sources.train_files) + ['val'] * len(sources.val_files)
                      + ['benchmark'] * len(benchmark_files))
            unique = list(dict.fromkeys(paths))
            results = dict(zip(unique, parallel_scan_shards(unique, root, workers=workers, cache_dir=cache_dir, **reader), strict=True))
            parts = (results[path] for path in paths)
        else:
            groups = ('train', 'val', 'benchmark')
            documents = labeled_documents(train_limit, val_limit, sources=sources)
            benchmark = (('benchmark', text) for text in iter_documents(benchmark_files, **reader))
            parts = scan_documents(root, groups, chain(documents, benchmark)).values()
        report = merge_audit_results(groups, parts, root / 'hashes.sqlite',
                                     benchmark_checked=bool(benchmark_files))
    if inputs != audit_inputs(sources, train_limit, val_limit, benchmark_files):
        raise ValueError("Corpus inputs changed during audit.")
    report["inputs"] = inputs
    return report
