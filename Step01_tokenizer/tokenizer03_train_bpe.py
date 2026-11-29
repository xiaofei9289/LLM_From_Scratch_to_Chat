"""组织 Byte-level BPE 训练，并生成最终词表与合并规则。"""

from collections import Counter
from typing import Iterable

from .tokenizer01_bpe_core import (
    BpeTables,
    BpeTrainingState,
    SPECIAL_TOKENS,
    TokenPair,
    initialize_vocab,
    pre_tokenize_text,
)


def _count_pre_tokens(texts: str | Iterable[str]) -> Counter[bytes]:
    """逐篇读取文本，只统计不同 Pre-token 出现了多少次。"""
    if isinstance(texts, str):
        texts = [texts]

    frequencies: Counter[bytes] = Counter()
    for text in texts:
        frequencies.update(pre_tokenize_text(text))
    return frequencies


def _register_special_tokens(
    vocab: dict[int, bytes], specials: list[str]
) -> dict[str, int]:
    """最后追加特殊 Token，并返回各自的 ID。"""
    special_token_to_id = {}
    for special in specials:
        token_id = len(vocab)
        special_token_to_id[special] = token_id
        vocab[token_id] = special.encode("utf-8")
    return special_token_to_id


def train_bpe(
    texts: str | Iterable[str],
    vocab_size: int | None = None,
    special_tokens: list[str] | None = None,
    min_frequency: int = 1,
) -> BpeTables:
    """训练 Byte-level BPE。目标词表大小是上限，包含特殊 Token。"""
    if min_frequency < 1:
        raise ValueError("min_frequency must be >= 1")

    specials = list(dict.fromkeys(
        SPECIAL_TOKENS if special_tokens is None else special_tokens
    ))
    merges_needed = None if vocab_size is None else vocab_size - 256 - len(specials)
    if merges_needed is not None and merges_needed < 0:
        raise ValueError("vocab_size must fit all 256 bytes and the special tokens")

    vocab = initialize_vocab()
    merges: dict[TokenPair, int] = {}

    if merges_needed == 0:
        special_map = _register_special_tokens(vocab, specials)
        return BpeTables(vocab, merges, special_map)

    state = BpeTrainingState(_count_pre_tokens(texts))

    while merges_needed is None or len(merges) < merges_needed:
        best = state.pop_best_pair(min_frequency)
        if best is None:
            break

        new_id = len(vocab)
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]
        merges[best] = new_id
        state.merge_pair(best, new_id)

    special_map = _register_special_tokens(vocab, specials)
    return BpeTables(vocab, merges, special_map)
