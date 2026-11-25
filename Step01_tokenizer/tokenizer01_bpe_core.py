"""Byte-level BPE 训练用的小工具。"""

from collections import Counter

import regex


TokenPair = tuple[int, int]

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
        # bytes 可以直接作为 Counter 的键，没必要转成 tuple[int, ...]。
        piece = match.group().encode("utf-8")
        counts[piece] += 1

    return counts


def merge_token_pairs(
    tokens: list[int], pair: TokenPair, new_id: int
) -> list[int]:
    """从左到右合并指定 Pair；保留给验证脚本使用。"""
    result = []
    i = 0

    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(tokens[i])
            i += 1

    return result
