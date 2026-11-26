"""准备 GPT 预训练数据：读取文本 -> Token IDs -> .bin -> 训练索引。"""

from pathlib import Path
import time

from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step00_corpus.corpus00_config import ResolvedSources
from Step00_corpus.corpus01_sources import resolve_sources, labeled_documents
from Step02_data.data00_config import DataConfig
from Step02_data.data01_preparation import encode_split_documents
from Step02_data.data02_binary_writer import TokenBinWriter
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data04_index_builder import build_and_save_indices


# 保留原有常量名，兼容已有导入。
DEFAULT_DATA_CONFIG = DataConfig()
OUTPUT_DIR = Path(DEFAULT_DATA_CONFIG.output_dir)
CONTEXT_LENGTH = DEFAULT_DATA_CONFIG.context_length


# ===== 执行完整数据准备流程 =====
def prepare_dataset(config: DataConfig, *, sources: ResolvedSources | None = None):
    if sources is None:
        sources = resolve_sources()

    output_dir = Path(config.output_dir).resolve()
    tokenizer = ByteLevelBPETokenizer.load(config.tokenizer_path)
    # 保存实际用于编码语料的 Tokenizer 身份。
    tokenizer_sha256 = tokenizer.fingerprint
    bos_id = tokenizer.encode_special("<|bos|>")
    dtype = "uint16" if len(tokenizer.vocab) <= 65536 else "uint32"

    # 每次构建独立版本；即使两个进程同时准备同一版本，也只能有一个创建成功。
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(
            f"Dataset 版本目录已存在：{output_dir}，请指定新的版本目录。"
        ) from None

    index_dir = output_dir / "indices"

    if min(config.num_workers, config.num_threads, config.encode_batch_size) < 1:
        raise ValueError("Parallel preparation parameters must be positive")
    explicit = sources.val_files is not None and config.train_limit is None and config.val_limit is None
    started = time.perf_counter()
    if explicit and (config.num_workers > 1 or config.shard_cache_dir is not None):
        from Step02_data.data08_parallel_encoding import parallel_encode_shards
        timings = parallel_encode_shards(sources, config, output_dir, dtype, tokenizer_sha256)
    else:
        # 分批编码文档，逐篇写入 Train / Val 的二进制文件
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
                num_threads=config.num_threads,
            ):
                writers[split].append_document(token_ids)
        timings = dict(encoding_seconds=time.perf_counter()-started, merge_seconds=0.0)

    started = time.perf_counter()
    # 从二进制文件创建 Memmap，并生成三个训练索引
    for split in ("train", "val"):
        corpus = IndexedTokenCorpus(output_dir / split)
        print(f"{split}: {corpus.num_documents} 篇，{corpus.num_tokens} 个 Token")

        if corpus.num_tokens <= config.context_length:
            if split == "train":
                raise ValueError("训练数据不足，请检查数据源或减小 CONTEXT_LENGTH")
            print("验证集 Token 不足，跳过验证索引")
            continue

        build_and_save_indices(
            corpus=corpus,
            output_dir=index_dir,
            context_length=config.context_length,
            num_epochs=1,
            seed=sources.seed,
            prefix=split,
            shuffle=(split == "train"),
        )

    # 语料文件已关闭，所需索引全部构建成功后才发布完成标记。
    (output_dir / "_SUCCESS").touch()
    print(f"数据准备完成：{output_dir}")
    return {**timings, "index_seconds": time.perf_counter()-started}


if __name__ == "__main__":
    prepare_dataset(DataConfig())
