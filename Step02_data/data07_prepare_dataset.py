"""准备 GPT 预训练数据：文本 -> Token IDs -> .bin -> 训练索引。"""

from dataclasses import dataclass
from pathlib import Path
import time
from tempfile import TemporaryDirectory

from Step00_corpus.corpus00_config import ResolvedSources
from Step00_corpus.corpus01_sources import resolve_sources, labeled_documents
from Step00_corpus.corpus04_parallel_audit import audit_corpus, audit_inputs
from Step02_data.data01_preparation import encode_split_documents
from Step02_data.data02_binary_writer import TokenBinWriter
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data09_dataset_manifest import publish_pretraining
from Step02_data.data04_index_builder import build_and_save_indices


@dataclass
class DataConfig:
    train_limit: int | None = None  # 最多处理多少篇训练文档；None 表示全部
    val_limit: int | None = None    # 最多处理多少篇验证文档；None 表示全部
    context_length: int = 256      # GPT 每个训练样本的输入长度
    output_dir: str | Path = "outputs/data/v001"  # 每次准备新数据时使用新版本目录
    tokenizer_path: str | Path = "outputs/tokenizer.json"  # 本次编码使用的词表

    # 仅控制数据编码；PyTorch DataLoader 的 num_workers 单独配置。
    encoding_workers: int = 1
    encoding_threads: int = 8
    encode_batch_size: int = 256
    shard_cache_dir: str | Path | None = None


def prepare_dataset(config: DataConfig, *, sources: ResolvedSources | None = None,
                    audit=None, benchmark_files=()):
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
    bos_id = tokenizer.encode_special("<|bos|>")
    dtype = "uint16" if len(tokenizer.vocab) <= 65536 else "uint32"

    if output_dir.exists():
        raise FileExistsError(f"Dataset 版本目录已存在：{output_dir}")
    inputs = audit_inputs(sources, config.train_limit, config.val_limit, benchmark_files)
    if audit is None and (sources.val_files is not None or benchmark_files):
        cache = Path(config.shard_cache_dir) / "audit" if config.shard_cache_dir else None
        audit = audit_corpus(sources, train_limit=config.train_limit, val_limit=config.val_limit,
                             benchmark_files=benchmark_files, cache_dir=cache)
    if audit is not None:
        if audit.get("inputs") != inputs:
            raise ValueError("Corpus audit does not match these sources, splits or reader settings.")
        if audit["train_val_overlap"] or audit["train_benchmark_overlap"] or audit["val_benchmark_overlap"]:
            raise ValueError("Exact train/validation or benchmark overlap.")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".dataset-") as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        timings = build_dataset(config, sources, tokenizer, bos_id, dtype, staged, parallel_requested)
        if inputs != audit_inputs(sources, config.train_limit, config.val_limit, benchmark_files):
            raise ValueError("Corpus inputs changed during dataset preparation.")
        if output_dir.exists():
            raise FileExistsError(output_dir)
        staged.rename(output_dir)
    print(f"数据准备完成：{output_dir}")
    return timings


def build_dataset(config, sources, tokenizer, bos_id, dtype, output_dir, parallel_requested):
    tokenizer_sha256 = tokenizer.fingerprint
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

    del corpus
    publish_pretraining(output_dir, tokenizer_sha256, config.context_length,
                        validation=(index_dir / "val_shuffle_idx.npy").exists())
    return {**timings, "index_seconds": time.perf_counter() - started}
