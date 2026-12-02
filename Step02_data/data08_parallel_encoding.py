"""冻结词表后按文件编码；进程内临时分片和有序拼接保持原数据格式。"""
from pathlib import Path
import time
from tempfile import TemporaryDirectory

from Step00_corpus.corpus02_reader import iter_documents
from Step00_corpus.corpus04_parallel_audit import ordered_map
from Step00_corpus.corpus05_shard_cache import build_shard, file_sha256
from Step02_data.data01_preparation import encode_documents
from Step02_data.data02_binary_writer import TokenBinWriter

_TOKENIZER = None


def init_encoder(path, expected):
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    global _TOKENIZER
    _TOKENIZER = ByteLevelBPETokenizer.load(path)
    if _TOKENIZER.fingerprint != expected:
        raise ValueError('Tokenizer changed before worker initialization')


def encode_shard(task):
    path, column, delimiter, root, dtype, fingerprint, batch_size, threads, index, code = task
    persistent = code is not None

    def build(part):
        texts = iter_documents(path, text_column=column, delimiter=delimiter)
        bos = _TOKENIZER.encode_special("<|bos|>")
        with TokenBinWriter(part / "tokens", dtype, fingerprint) as writer:
            for ids in encode_documents(texts, _TOKENIZER, bos_token_id=bos,
                                        batch_size=batch_size, num_threads=threads):
                writer.append_document(ids)

    names = ("tokens.bin", "tokens.offsets.bin", "tokens.meta.json")
    return build_shard(root if persistent else root / str(index), path,
                       ("encode", column, delimiter, dtype, fingerprint, code), names,
                       build, persistent=persistent)


def merge_encoded_shards(parts, prefix, dtype, fingerprint):
    with TokenBinWriter(prefix, dtype, fingerprint) as writer:
        for part in parts:
            writer.append_shard(part / "tokens")


def parallel_encode_shards(sources, config, output_dir, dtype, fingerprint):
    with TemporaryDirectory(prefix='encoded_shards_', dir=output_dir) as temp:
        root = Path(temp)
        code = None
        if config.shard_cache_dir is not None:
            root = Path(config.shard_cache_dir) / "encode"
            root.mkdir(parents=True, exist_ok=True)
            here = Path(__file__)
            code = [file_sha256(path) for path in (
                here, here.with_name("data01_preparation.py"), here.with_name("data02_binary_writer.py"),
                here.parent.parent / "Step00_corpus/corpus02_reader.py",
                here.parent.parent / "Step01_tokenizer/tokenizer02_tokenizer.py",
            )]
        # 同一份原始文件只调度一次；最终仍按原顺序合并，保留重复出现的文件。
        paths = list(dict.fromkeys([*sources.train_files, *sources.val_files]))
        tasks = [(p, sources.text_column, sources.txt_delimiter, root, dtype, fingerprint,
                  config.encode_batch_size, config.encoding_threads, i, code) for i,p in enumerate(paths)]
        started = time.perf_counter()
        results = {}
        parts = ordered_map(encode_shard, tasks, config.encoding_workers,
                            initializer=init_encoder, initargs=(config.tokenizer_path, fingerprint))
        for i, (path, part) in enumerate(zip(paths, parts, strict=True), 1):
            results[path] = part
            if i % 10 == 0 or i == len(paths):
                print(f"[ENCODE] {i}/{len(paths)} files encoded", flush=True)
        encoding_seconds = time.perf_counter() - started
        started = time.perf_counter()
        for split, files in [('train', sources.train_files), ('val', sources.val_files)]:
            merge_encoded_shards((results[p] for p in files), output_dir/split, dtype, fingerprint)
        return dict(encoding_seconds=encoding_seconds, merge_seconds=time.perf_counter()-started)
