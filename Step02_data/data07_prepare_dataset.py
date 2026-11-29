"""准备 GPT 预训练数据：文本 -> Token IDs -> .bin -> 训练索引。"""

from pathlib import Path
import time

from Step00_corpus.corpus00_config import ResolvedSources
from Step00_corpus.corpus01_sources import resolve_sources, labeled_documents
from Step02_data.data00_config import DataConfig
from Step02_data.data01_preparation import encode_split_documents
from Step02_data.data02_binary_writer import TokenBinWriter
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data04_index_builder import build_and_save_indices


def prepare_dataset(config: DataConfig, *, sources: ResolvedSources | None = None):
    # 在下载、加载 Tokenizer 或创建输出目录前检查配置。
    if config.context_length <= 0:
        raise ValueError("context_length 必须大于 0")
    if config.train_limit is not None and config.train_limit <= 0:
        raise ValueError("train_limit 必须大于 0 或为 None")
    if config.val_limit is not None and config.val_limit < 0:
        raise ValueError("val_limit 必须大于或等于 0 或为 None")
    if min(config.encoding_workers, config.encoding_threads, config.encode_batch_size) < 1:
        raise ValueError("Encoding workers, threads and batch size must be positive")

    if sources is None:
        sources = resolve_sources()

    explicit_splits = (
        sources.val_files is not None
        and config.train_limit is None
        and config.val_limit is None
    )
    parallel_requested = config.encoding_workers > 1 or config.shard_cache_dir is not None
    if parallel_requested and not explicit_splits:
        raise ValueError(
            "Parallel encoding requires explicit train/validation files and unlimited splits"
        )

    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer

    output_dir = Path(config.output_dir).resolve()
    tokenizer = ByteLevelBPETokenizer.load(config.tokenizer_path)
    tokenizer_sha256 = tokenizer.fingerprint
    bos_id = tokenizer.encode_special("<|bos|>")
    dtype = "uint16" if len(tokenizer.vocab) <= 65536 else "uint32"

    # 每次构建独立版本；已存在目录不得覆盖。
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(
            f"Dataset 版本目录已存在：{output_dir}，请指定新的版本目录。"
        ) from None

    index_dir = output_dir / "indices"
    started = time.perf_counter()
    if parallel_requested:
        from Step02_data.data08_parallel_encoding import parallel_encode_shards
        timings = parallel_encode_shards(sources, config, output_dir, dtype, tokenizer_sha256)
    else:
        # 分批编码文档，逐篇写入 Train / Val 的二进制文件。
        with (
            TokenBinWriter(output_dir / "train", dtype, tokenizer_sha256) as train_writer,
            TokenBinWriter(output_dir / "val", dtype, tokenizer_sha256) as val_writer,
        ):
            writers = {"train": train_writer, "val": val_writer}
            for split, token_ids in encode_split_documents(
                labeled_documents(config.train_limit, config.val_limit, sources=sources),
                tokenizer,
                bos_token_id=bos_id,
                batch_size=config.encode_batch_size,
                num_threads=config.encoding_threads,
            ):
                writers[split].append_document(token_ids)
        timings = dict(encoding_seconds=time.perf_counter() - started, merge_seconds=0.0)

    started = time.perf_counter()
    # 从二进制文件创建 Memmap，并生成三个训练索引。
    for split in ("train", "val"):
        corpus = IndexedTokenCorpus(output_dir / split)
        print(f"{split}: {corpus.num_documents} 篇，{corpus.num_tokens} 个 Token")

        if corpus.num_tokens <= config.context_length:
            if split == "train":
                raise ValueError("训练数据不足，请检查数据源或减小 context_length")
            print("验证集 Token 不足，跳过验证索引")
            continue

        build_and_save_indices(
            corpus=corpus,
            output_dir=index_dir,
            context_length=config.context_length,
            seed=sources.seed,
            prefix=split,
            shuffle=(split == "train"),
        )

    # 所需索引全部构建成功后才发布完成标记。
    (output_dir / "_SUCCESS").touch()
    print(f"数据准备完成：{output_dir}")
    return {**timings, "index_seconds": time.perf_counter() - started}
