"""冻结词表后按文件编码；分片缓存和有序拼接保持原数据格式。"""
import json
from pathlib import Path
import shutil
import time
import numpy as np

from Step00_corpus.corpus02_reader import iter_documents
from Step00_corpus.corpus04_parallel_audit import (ordered_map, cache_workspace, cached_part,
                                                   source_identity, code_identity)
from Step02_data.data01_preparation import encode_documents
from Step02_data.data02_binary_writer import TokenBinWriter

_TOKENIZER = None
_FILES = ('tokens.bin', 'tokens.offsets.bin', 'tokens.meta.json')


def init_encoder(path, expected):
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    global _TOKENIZER
    _TOKENIZER = ByteLevelBPETokenizer.load(path)
    if _TOKENIZER.fingerprint != expected:
        raise ValueError('Tokenizer changed before worker initialization')


def encode_shard(task):
    path, column, delimiter, root, dtype, fingerprint, batch_size, threads, version, slot = task
    before = source_identity(path)
    identity = dict(kind='encoding', source=before, column=column, delimiter=delimiter,
                    tokenizer=fingerprint, dtype=dtype, code=version, slot=slot)

    def build(out):
        with TokenBinWriter(out/'tokens', dtype, fingerprint) as writer:
            for ids in encode_documents(iter_documents(path, text_column=column, delimiter=delimiter),
                                        _TOKENIZER, bos_token_id=_TOKENIZER.encode_special('<|bos|>'),
                                        batch_size=batch_size, num_threads=threads):
                writer.append_document(ids)
        if source_identity(path) != before:
            raise ValueError(f'Source changed: {path}')

    return cached_part(root, identity, _FILES, build)


def merge_encoded_shards(parts, prefix, dtype, fingerprint):
    # 用现有 Writer 创建相同的 metadata；只对已有片段做批量拼接。
    with TokenBinWriter(prefix, dtype, fingerprint) as writer:
        for part in parts:
            meta = json.loads((part/'tokens.meta.json').read_text(encoding='utf-8'))
            offsets = np.fromfile(part/'tokens.offsets.bin', dtype='<u8')
            if (meta['dtype'] != dtype or meta['tokenizer_sha256'] != fingerprint
                    or len(offsets) != meta['num_documents']+1 or offsets[0] != 0
                    or offsets[-1] != meta['num_tokens'] or np.any(offsets[1:] <= offsets[:-1])
                    or (part/'tokens.bin').stat().st_size != meta['num_tokens']*writer.dtype.itemsize):
                raise ValueError(f'Invalid encoded shard: {part}')
            with (part/'tokens.bin').open('rb') as f:
                shutil.copyfileobj(f, writer.bin_file, length=8*1024*1024)
            (offsets[1:] + writer.num_tokens).astype('<u8').tofile(writer.offsets_file)
            writer.num_tokens += meta['num_tokens']
            writer.num_documents += meta['num_documents']


def parallel_encode_shards(sources, config, output_dir, dtype, fingerprint):
    if sources.val_files is None or config.train_limit is not None or config.val_limit is not None:
        raise ValueError('Parallel encoding requires explicit unlimited splits')
    here = Path(__file__)
    project = here.parent.parent
    version = code_identity(here, here.with_name('data01_preparation.py'), here.with_name('data02_binary_writer.py'),
                            project/'Step00_corpus/corpus02_reader.py', project/'Step00_corpus/corpus04_parallel_audit.py',
                            project/'Step01_tokenizer/tokenizer02_tokenizer.py')
    with cache_workspace(config.shard_cache_dir) as root:
        # 同一份原始文件只调度一次；最终仍按原顺序合并，保留重复出现的文件。
        paths = list(dict.fromkeys([*sources.train_files, *sources.val_files]))
        tasks = [(p, sources.text_column, sources.txt_delimiter, root, dtype, fingerprint,
                  config.encode_batch_size, config.encoding_threads, version, i) for i,p in enumerate(paths)]
        started = time.perf_counter()
        results = {}
        parts = ordered_map(encode_shard, tasks, config.encoding_workers,
                            initializer=init_encoder, initargs=(config.tokenizer_path, fingerprint))
        for i, (path, part) in enumerate(zip(paths, parts, strict=True), 1):
            results[path] = part
            if i % 10 == 0 or i == len(paths):
                print(f"[ENCODE] {i}/{len(paths)} files ready (built or reused)", flush=True)
        encoding_seconds = time.perf_counter() - started
        started = time.perf_counter()
        for split, files in [('train', sources.train_files), ('val', sources.val_files)]:
            merge_encoded_shards((results[p] for p in files), output_dir/split, dtype, fingerprint)
        return dict(encoding_seconds=encoding_seconds, merge_seconds=time.perf_counter()-started)
