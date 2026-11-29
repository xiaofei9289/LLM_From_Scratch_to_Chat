"""Byte-level BPE 的基础定义与训练核心算法。"""

from collections import Counter, defaultdict
import heapq

import regex


TokenPair = tuple[int, int]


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


# Nanochat 风格的 Special Tokens：训练普通 BPE 后再分配 ID。
SPECIAL_TOKENS = [
    "<|bos|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|python_start|>",
    "<|python_end|>",
    "<|output_start|>",
    "<|output_end|>",
]

# 训练和 tiktoken 编码都使用这条正则表达式。
SPLIT_PATTERN_STRING = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+"
    r"|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*"
    r"|\s*[\r\n]|\s+(?!\S)|\s+"
)
SPLIT_PATTERN = regex.compile(SPLIT_PATTERN_STRING)


def initialize_vocab() -> dict[int, bytes]:
    """生成 256 个基础 Byte Token。"""
    return {i: bytes([i]) for i in range(256)}


def pre_tokenize_text(text: str) -> Counter[bytes]:
    """统计一篇文档中每个 Pre-token 出现的次数。"""
    counts: Counter[bytes] = Counter()

    for match in SPLIT_PATTERN.finditer(text):
        counts[match.group().encode("utf-8")] += 1

    return counts


class BpeTrainingState:
    """保存 BPE 训练状态，并执行 Pair 选择、局部合并和堆更新。"""

    def __init__(self, frequencies: Counter[bytes]):
        # 数组下标就是链表节点位置；-1 表示没有前后节点。
        self.token: list[int] = []
        self.prev: list[int] = []
        self.next_: list[int] = []
        self.word_of: list[int] = []
        self.word_freqs: list[int] = []

        # Pair 词频和位置。Pre-token 出现 N 次，其 Pair 也计 N 次。
        self.pair_counts: Counter[TokenPair] = Counter()
        self.pair_positions: dict[TokenPair, set[int]] = defaultdict(set)
        self.heap: list[tuple[int, TokenPair]] = []

        for word_id, (word_bytes, freq) in enumerate(frequencies.items()):
            self.word_freqs.append(freq)
            start = len(self.token)

            for k, byte in enumerate(word_bytes):
                idx = len(self.token)
                self.token.append(byte)
                self.prev.append(idx - 1 if k > 0 else -1)
                self.next_.append(idx + 1 if k + 1 < len(word_bytes) else -1)
                self.word_of.append(word_id)

            for idx in range(start, len(self.token) - 1):
                pair = (self.token[idx], self.token[idx + 1])
                self.pair_counts[pair] += freq
                self.pair_positions[pair].add(idx)

        # heapq 是最小堆，使用负词频实现最大堆；Pair 同频时按 ID 字典序选择。
        self.heap = [
            (-count, pair)
            for pair, count in self.pair_counts.items()
            if count > 0
        ]
        heapq.heapify(self.heap)

    def pop_best_pair(self, min_frequency: int = 1) -> TokenPair | None:
        """返回当前最高频 Pair；没有满足最低频率的 Pair 时返回 None。"""
        while self.heap:
            negative_count, pair = heapq.heappop(self.heap)
            count = self.pair_counts.get(pair, 0)
            if -negative_count == count:
                if count < min_frequency:
                    heapq.heappush(self.heap, (negative_count, pair))
                    return None
                return pair
        return None

    def merge_pair(self, pair: TokenPair, new_id: int) -> None:
        """合并指定 Pair 的所有有效位置，并只更新受影响的相邻 Pair。"""
        left_id, right_id = pair
        starts = list(self.pair_positions[pair])

        if left_id == right_id:
            # 例如 aaaa 的 aa 出现位置重叠，必须从左到右合并。
            starts.sort()

        changed: set[TokenPair] = set()
        for start in starts:
            right = self.next_[start]
            if right == -1:
                continue
            if self.token[start] != left_id or self.token[right] != right_id:
                continue

            left_neighbor = self.prev[start]
            right_neighbor = self.next_[right]

            # 合并前删除旧边界（最多三个）。
            if left_neighbor != -1:
                self._remove_boundary(left_neighbor, changed)
            self._remove_boundary(start, changed)
            if right_neighbor != -1:
                self._remove_boundary(right, changed)

            # 合并两个节点：保留 start，删除 right。
            self.token[start] = new_id
            self.next_[start] = right_neighbor
            if right_neighbor != -1:
                self.prev[right_neighbor] = start
            self.prev[right] = -1
            self.next_[right] = -1

            # 合并后登记新边界（最多两个）。
            if left_neighbor != -1:
                self._add_boundary(left_neighbor, changed)
            if right_neighbor != -1:
                self._add_boundary(start, changed)

        if self.pair_counts[pair] != 0 or self.pair_positions[pair]:
            raise AssertionError(f"Merge failed to consume pair {pair}")
        self.pair_positions.pop(pair, None)
        self._update_heap(changed)

    def _remove_boundary(self, start: int, changed: set[TokenPair]) -> None:
        right = self.next_[start]
        if right == -1:
            return
        pair = (self.token[start], self.token[right])
        self.pair_positions[pair].remove(start)
        self.pair_counts[pair] -= self.word_freqs[self.word_of[start]]
        changed.add(pair)

    def _add_boundary(self, start: int, changed: set[TokenPair]) -> None:
        right = self.next_[start]
        if right == -1:
            return
        pair = (self.token[start], self.token[right])
        self.pair_positions[pair].add(start)
        self.pair_counts[pair] += self.word_freqs[self.word_of[start]]
        changed.add(pair)

    def _update_heap(self, changed: set[TokenPair]) -> None:
        for pair in changed:
            count = self.pair_counts[pair]
            if count > 0:
                heapq.heappush(self.heap, (-count, pair))
            else:
                self.pair_counts.pop(pair, None)
                self.pair_positions.pop(pair, None)

        # 丢弃过多的旧堆记录，避免堆无限积累。
        if len(self.heap) > max(2048, 4 * len(self.pair_counts)):
            self.heap = [
                (-count, pair)
                for pair, count in self.pair_counts.items()
                if count > 0
            ]
            heapq.heapify(self.heap)
