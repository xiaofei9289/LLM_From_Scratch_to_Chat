"""纯 Python BPE 训练：词频统计 -> 双向链表 -> 最大堆 -> 局部合并。"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Iterable

from .tokenizer01_bpe_core import (
    TokenPair,
    SPECIAL_TOKENS,
    initialize_vocab,
    pre_tokenize_text,
)


class BpeTables:
    """训练结果：词表、合并规则、特殊 Token ID。"""

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: dict[TokenPair, int],
        special_token_to_id: dict[str, int],
    ):
        self.vocab = vocab
        self.merges = merges
        self.special_token_to_id = special_token_to_id

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def num_mergeable_tokens(self) -> int:
        return len(self.vocab) - len(self.special_token_to_id)


class _BpeTrainingState:
    """训练期间共用的数据，集中放在一起，避免函数传入很多参数。"""

    def __init__(self):
        # 双向链表：数组下标就是节点位置，-1 表示没有前后节点。
        self.token: list[int] = []
        self.prev: list[int] = []
        self.next_: list[int] = []
        self.word_of: list[int] = []
        self.word_freqs: list[int] = []

        # Pair 词频和位置。一个 Pre-token 出现 N 次，其 Pair 也要计 N 次。
        self.pair_counts: Counter[TokenPair] = Counter()
        self.pair_positions: dict[TokenPair, set[int]] = defaultdict(set)

        # 堆中使用负词频，模拟最大堆。
        self.heap: list[tuple[int, TokenPair]] = []

    def remove_boundary(self, start: int, changed: set[TokenPair]) -> None:
        """删除 start 与右邻居之间的旧 Pair。"""
        right = self.next_[start]
        if right == -1:
            return
        pair = (self.token[start], self.token[right])
        self.pair_positions[pair].remove(start)
        self.pair_counts[pair] -= self.word_freqs[self.word_of[start]]
        changed.add(pair)

    def add_boundary(self, start: int, changed: set[TokenPair]) -> None:
        """登记 start 与右邻居之间的新 Pair。"""
        right = self.next_[start]
        if right == -1:
            return
        pair = (self.token[start], self.token[right])
        self.pair_positions[pair].add(start)
        self.pair_counts[pair] += self.word_freqs[self.word_of[start]]
        changed.add(pair)


def _count_pre_tokens(texts: str | Iterable[str]) -> Counter[bytes]:
    """逐篇读取文本，只统计不同 Pre-token 出现了多少次。"""
    if isinstance(texts, str):
        texts = [texts]

    frequencies: Counter[bytes] = Counter()
    for text in texts:
        frequencies.update(pre_tokenize_text(text))
    return frequencies


def _build_training_state(frequencies: Counter[bytes]) -> _BpeTrainingState:
    """从 Pre-token 的 bytes 建立链表、Pair 统计表和最大堆。"""
    state = _BpeTrainingState()

    for word_id, (word_bytes, freq) in enumerate(frequencies.items()):
        state.word_freqs.append(freq)
        start = len(state.token)

        # 每个 byte 都变成一个链表节点。
        for k, byte in enumerate(word_bytes):
            idx = len(state.token)
            state.token.append(byte)
            state.prev.append(idx - 1 if k > 0 else -1)
            state.next_.append(idx + 1 if k + 1 < len(word_bytes) else -1)
            state.word_of.append(word_id)

        # 记录这个 Pre-token 中每个相邻 Pair 的频率和位置。
        for idx in range(start, len(state.token) - 1):
            pair = (state.token[idx], state.token[idx + 1])
            state.pair_counts[pair] += freq
            state.pair_positions[pair].add(idx)

    # Python 的 heapq 是最小堆，所以使用 -count 实现最大堆。
    state.heap = [
        (-count, pair) for pair, count in state.pair_counts.items() if count > 0
    ]
    heapq.heapify(state.heap)
    return state


def _pop_best_pair(state: _BpeTrainingState) -> TokenPair | None:
    """弹出当前最高频 Pair，跳过已过期的堆记录。"""
    while state.heap:
        negative_count, pair = heapq.heappop(state.heap)
        if -negative_count == state.pair_counts[pair] and state.pair_counts[pair] > 0:
            return pair
    return None


def _merge_pair(state: _BpeTrainingState, pair: TokenPair, new_id: int) -> set[TokenPair]:
    """合并指定 Pair 的所有有效位置，只修改相邻的边界。"""
    left_id, right_id = pair
    starts = list(state.pair_positions[pair])

    if left_id == right_id:
        # 例如 aaaa 的 aa 出现位置重叠，必须从左到右合并。
        starts.sort()

    changed: set[TokenPair] = set()
    for start in starts:
        right = state.next_[start]
        if right == -1:
            continue  # 节点已经被之前的合并删除
        if state.token[start] != left_id or state.token[right] != right_id:
            continue  # 这个位置的 Pair 已经改变

        left_neighbor = state.prev[start]
        right_neighbor = state.next_[right]

        # 合并前：先删旧边界（最多三个）。
        if left_neighbor != -1:
            state.remove_boundary(left_neighbor, changed)
        state.remove_boundary(start, changed)
        if right_neighbor != -1:
            state.remove_boundary(right, changed)

        # 把两个节点合成一个；保留 start，删除 right。
        state.token[start] = new_id
        state.next_[start] = right_neighbor
        if right_neighbor != -1:
            state.prev[right_neighbor] = start
        state.prev[right] = -1
        state.next_[right] = -1

        # 合并后：登记新边界（最多两个）。
        if left_neighbor != -1:
            state.add_boundary(left_neighbor, changed)
        if right_neighbor != -1:
            state.add_boundary(start, changed)

    # 已合并的 Pair 不应再留下任何有效位置。
    if state.pair_counts[pair] != 0 or state.pair_positions[pair]:
        raise AssertionError(f"Merge failed to consume pair {pair}")
    state.pair_positions.pop(pair, None)
    return changed


def _update_heap(state: _BpeTrainingState, changed: set[TokenPair]) -> None:
    """只更新词频发生变化的 Pair，并定期清理过期堆记录。"""
    for pair in changed:
        count = state.pair_counts[pair]
        if count > 0:
            heapq.heappush(state.heap, (-count, pair))
        else:
            state.pair_counts.pop(pair, None)
            state.pair_positions.pop(pair, None)

    if len(state.heap) > max(2048, 4 * len(state.pair_counts)):
        state.heap = [
            (-count, pair)
            for pair, count in state.pair_counts.items()
            if count > 0
        ]
        heapq.heapify(state.heap)


def _register_special_tokens(
    vocab: dict[int, bytes], specials: list[str]
) -> dict[str, int]:
    """最后追加特殊 Token，并返回各自的 ID。"""
    special_token_to_id: dict[str, int] = {}
    for special in specials:
        idx = len(vocab)
        special_token_to_id[special] = idx
        vocab[idx] = special.encode("utf-8")
    return special_token_to_id


def train_bpe(
    texts: str | Iterable[str],
    vocab_size: int | None = None,
    special_tokens: list[str] | None = None,
    min_frequency: int = 1,
) -> BpeTables:
    """训练 Byte-level BPE。词表大小是上限，包含特殊 Token。

    min_frequency 默认 1，与 Nanochat 一致。
    """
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

    # 如果不需要 Merge，就无需读取语料。
    if merges_needed == 0:
        special_map = _register_special_tokens(vocab, specials)
        return BpeTables(vocab, merges, special_map)

    # ① 统计词频 -> ② 建立链表及堆。
    state = _build_training_state(_count_pre_tokens(texts))

    # ③ 选 Pair -> ④ 合并 -> ⑤ 更新堆，循环执行。
    while merges_needed is None or len(merges) < merges_needed:
        best = _pop_best_pair(state)
        if best is None or state.pair_counts[best] < min_frequency:
            break

        new_id = len(vocab)
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]
        merges[best] = new_id
        changed = _merge_pair(state, best, new_id)
        _update_heap(state, changed)

    # ⑥ BPE Merge 完成后再注册 Special Tokens。
    special_map = _register_special_tokens(vocab, specials)
    return BpeTables(vocab, merges, special_map)
