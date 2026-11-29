"""流式读取文档时，分批使用 tiktoken 编码；输出仍然是一篇篇 Token IDs。"""

from itertools import batched
from typing import Iterable, Iterator


def _encode_batch(
    texts: list[str],
    tokenizer,
    bos_token_id: int | None,
    num_threads: int,
) -> list[list[int]]:
    batch = tokenizer.encode_batch(texts, num_threads=num_threads)

    # 每篇文档单独添加 BOS，保留文档边界。
    if bos_token_id is not None:
        for token_ids in batch:
            token_ids.insert(0, bos_token_id)

    return batch


def encode_documents(
    documents: Iterable[str],
    tokenizer,
    bos_token_id: int | None = None,
    batch_size: int = 256,
    num_threads: int = 8,
) -> Iterator[list[int]]:
    # 一次只取 batch_size 篇，避免把全部语料加载到内存。
    nonempty_documents = (text for text in documents if text)

    for texts in batched(nonempty_documents, batch_size):
        yield from _encode_batch(list(texts), tokenizer, bos_token_id, num_threads)


def encode_split_documents(
    split_documents: Iterable[tuple[str, str]],
    tokenizer,
    bos_token_id: int | None = None,
    batch_size: int = 256,
    num_threads: int = 8,
) -> Iterator[tuple[str, list[int]]]:
    nonempty_documents = (
        (split, text) for split, text in split_documents if text
    )

    for items in batched(nonempty_documents, batch_size):
        # 把标签和文本暂时分开，只把文本交给 tiktoken。
        splits, texts = zip(*items)
        encoded_batch = _encode_batch(list(texts), tokenizer, bos_token_id, num_threads)

        # 按原顺序恢复标签，每次仍只输出一篇，兼容 TokenBinWriter。
        for split, token_ids in zip(splits, encoded_batch):
            yield split, token_ids
