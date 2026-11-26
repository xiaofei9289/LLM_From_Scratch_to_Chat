
import json
from pathlib import Path
import numpy as np


# 1. 决定文档读取顺序
def build_document_index(
    num_documents: int,
    num_epochs: int = 1,
    seed: int = 42,
    shuffle: bool = True,
) -> np.ndarray:

    if num_documents <= 0 or num_epochs <= 0:
        raise ValueError("文档数量和 Epoch 必须大于 0")

    rng = np.random.default_rng(seed)
    all_ids = []

    for _ in range(num_epochs):

        # 生成 [0, 1, 2, ..., N-1]
        ids = np.arange(num_documents, dtype=np.int64)

        if shuffle:
            rng.shuffle(ids)

        all_ids.append(ids)

    return np.concatenate(all_ids)


# 2. 决定训练样本的起止位置
def build_sample_index(
    corpus,
    document_index: np.ndarray,
    context_length: int,
) -> np.ndarray:

    if context_length <= 0:
        raise ValueError("context_length 必须大于 0")

    document_index = np.asarray(document_index, dtype=np.int64)
    if len(document_index) == 0:
        raise ValueError("document_index 不能为空")

    # 直接从 Memmap 文档边界取得长度，不逐篇调用 Python 方法。
    if document_index.min() < 0 or document_index.max() >= len(corpus):
        raise IndexError("文档 ID 超出范围")
    lengths = corpus.offsets[document_index + 1] - corpus.offsets[document_index]

    # 文档在拼接 Token 流中的起点，最后一个元素为总 Token 数。
    doc_starts = np.empty(len(document_index) + 1, dtype=np.int64)
    doc_starts[0] = 0
    np.cumsum(lengths, dtype=np.int64, out=doc_starts[1:])
    del lengths
    total_tokens = int(doc_starts[-1])

    # 每个样本需要 context_length + 1 个 Token。
    num_samples = (total_tokens - 1) // context_length
    if num_samples <= 0:
        raise ValueError("Token 数量不足")

    # 每行仍存储 [文档位置, 文档内偏移]，最后一行是终点边界。
    sample_index = np.empty((num_samples + 1, 2), dtype=np.int64)

    # 批量查找边界；分块避免大语料额外产生多个完整样本长度的数组。
    block_size = 1_000_000
    for first in range(0, num_samples + 1, block_size):
        last = min(first + block_size, num_samples + 1)
        positions = np.arange(first, last, dtype=np.int64) * context_length
        # right：恰好到达文档末尾时，归入下一篇文档。
        doc_positions = np.searchsorted(doc_starts[1:], positions, side="right")
        sample_index[first:last, 0] = doc_positions
        sample_index[first:last, 1] = positions - doc_starts[doc_positions]

    return sample_index


# 3. 决定训练样本的随机顺序
def build_shuffle_index(
    num_samples: int,
    seed: int = 42,
    shuffle: bool = True,
) -> np.ndarray:

    indices = np.arange(num_samples, dtype=np.int64)

    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    return indices


# 4. 统一入口：构建并保存三个索引及配置
def build_and_save_indices(
    corpus,
    output_dir: str | Path,
    context_length: int,
    num_epochs: int = 1,
    seed: int = 42,
    prefix: str = "train",
    shuffle: bool = True,
) -> dict[str, Path]:

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    document_idx = build_document_index(
        len(corpus), num_epochs, seed, shuffle
    )

    sample_idx = build_sample_index(
        corpus, document_idx, context_length
    )

    shuffle_idx = build_shuffle_index(
        len(sample_idx) - 1, seed, shuffle
    )

    paths = {
        "document": folder / f"{prefix}_document_idx.npy",
        "sample": folder / f"{prefix}_sample_idx.npy",
        "shuffle": folder / f"{prefix}_shuffle_idx.npy",
    }

    meta_path = folder / f"{prefix}_index_meta.json"
    meta_path.unlink(missing_ok=True)

    np.save(paths["document"], document_idx)
    np.save(paths["sample"], sample_idx)
    np.save(paths["shuffle"], shuffle_idx)

    # 记录构建 Sample Index 时使用的上下文长度。
    meta_path.write_text(
        json.dumps({"context_length": context_length}, indent=2),
        encoding="utf-8",
    )

    return paths
