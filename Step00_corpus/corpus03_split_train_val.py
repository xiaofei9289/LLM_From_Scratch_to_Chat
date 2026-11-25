"""可选的数据集划分模块。仅在原始语料未划分 Train / Val 时调用。"""

import hashlib
from typing import Iterable, Iterator


def split_documents(
    documents: Iterable[str],
    val_ratio: float = 0.01,
    seed: int = 42,
) -> Iterator[tuple[str, str]]:
    """逐篇返回 ('train', text) 或 ('val', text)，不打乱文档顺序。"""
    if not 0 <= val_ratio <= 1:
        raise ValueError("val_ratio 必须在 0~1 之间")

    for text in documents:
        # 同一 seed + 同一文本 -> 同一哈希值 -> 同一划分
        data = f"{seed}:{text}".encode("utf-8")
        digest = hashlib.sha256(data).digest()
        number = int.from_bytes(digest[:4], "big")
        score = number / 2**32

        if score < val_ratio:
            yield "val", text
        else:
            yield "train", text
