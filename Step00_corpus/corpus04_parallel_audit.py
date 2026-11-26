"""分片级语料扫描：标准库进程池、持久化哈希片段和全局审计。"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, closing
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory, mkdtemp
from itertools import batched

from Step00_corpus.corpus02_reader import iter_documents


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


def content_identity(path):
    path = Path(path)
    with path.open('rb') as f:
        return {'bytes': path.stat().st_size, 'sha256': hashlib.file_digest(f, 'sha256').hexdigest()}


def source_identity(path):
    return {**content_identity(path), 'format': Path(path).suffix.lower()}


def code_identity(*paths):
    return [content_identity(p)['sha256'] for p in paths]


@contextmanager
def cache_workspace(cache_dir):
    if cache_dir is None:
        with TemporaryDirectory(prefix='shard_parts_') as temp:
            yield Path(temp)
    else:
        path = Path(cache_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        yield path


def cached_part(root, identity, names, build):
    """单个协调器拥有缓存目录；完整产物先写临时目录，再原子发布。"""
    root = Path(root)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    target = root / key
    marker = target / '_SUCCESS'
    try:
        data = json.loads(marker.read_text(encoding='utf-8'))
        if data['identity'] == identity and data['files'] == {n: content_identity(target/n) for n in names}:
            return target
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if target.exists():
        shutil.rmtree(target)
    temp = Path(mkdtemp(prefix='.part_', dir=root))
    try:
        build(temp)
        data = {'identity': identity, 'files': {n: content_identity(temp/n) for n in names}}
        (temp/'_SUCCESS').write_text(json.dumps(data, sort_keys=True), encoding='utf-8')
        temp.rename(target)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return target


def empty_counts():
    return dict(documents=0, characters=0, utf8_bytes=0, whitespace_only=0,
                min_chars=None, max_chars=0, duplicate_documents=0)


def scan_shard(task):
    path, column, delimiter, root, version, slot = task
    before = source_identity(path)
    identity = dict(kind='audit', source=before, column=column, delimiter=delimiter, code=version, slot=slot)

    def build(out):
        stats = empty_counts()
        with (out/'hashes.bin').open('wb') as f:
            for text in iter_documents(path, text_column=column, delimiter=delimiter):
                raw = text.encode('utf-8'); length = len(text)
                stats['documents'] += 1
                stats['characters'] += length
                stats['utf8_bytes'] += len(raw)
                stats['whitespace_only'] += int(not text.strip())
                stats['min_chars'] = length if stats['min_chars'] is None else min(stats['min_chars'], length)
                stats['max_chars'] = max(stats['max_chars'], length)
                f.write(hashlib.sha256(raw).digest())
        if source_identity(path) != before:
            raise ValueError(f'Source changed: {path}')
        (out/'stats.json').write_text(json.dumps(stats), encoding='utf-8')

    part = cached_part(root, identity, ('hashes.bin', 'stats.json'), build)
    return part


def parallel_scan_shards(paths, root, *, workers=1, text_column='text', delimiter='<|endoftext|>'):
    version = code_identity(Path(__file__), Path(__file__).with_name('corpus02_reader.py'))
    tasks = [(p, text_column, delimiter, root, version, i) for i,p in enumerate(paths)]
    yield from ordered_map(scan_shard, tasks, workers)


def read_hashes(part):
    with (part/'hashes.bin').open('rb') as f:
        while chunk := f.read(32 * 8192):
            if len(chunk) % 32:
                raise ValueError('Invalid hash fragment')
            yield from (chunk[i:i+32] for i in range(0, len(chunk), 32))


def merge_audit_results(groups, parts, db_path):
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
                    benchmark_checked='benchmark' in groups,
                    scope='exact UTF-8 document hashes; reader-filtered documents; no near-duplicate or substring detection')


def parallel_audit(sources, benchmark_files=(), *, workers=1, cache_dir=None):
    """独立 Train/Val、无限额时才使用；全局统计仍按原定义。"""
    if sources.val_files is None:
        raise ValueError('Parallel audit requires explicit validation files')
    paths = [*sources.train_files, *sources.val_files, *benchmark_files]
    groups = ['train']*len(sources.train_files) + ['val']*len(sources.val_files) + ['benchmark']*len(benchmark_files)
    # 相同文件可能在列表重复出现：只调度一次，归并时仍保留每次出现。
    unique = list(dict.fromkeys(paths))
    with cache_workspace(cache_dir) as root, TemporaryDirectory(prefix='audit_db_') as tmp:
        parts = dict(zip(unique, parallel_scan_shards(unique, root, workers=workers,
                     text_column=sources.text_column, delimiter=sources.txt_delimiter), strict=True))
        return merge_audit_results(groups, (parts[p] for p in paths), Path(tmp)/'hashes.sqlite')
