"""使用 Python 训练好的 BPE 词表，通过 tiktoken 快速编码和解码。"""

import hashlib
import json
from pathlib import Path

import tiktoken

from .tokenizer01_bpe_core import BpeTables, SPLIT_PATTERN_STRING


class ByteLevelBPETokenizer:
    def __init__(self, tables: BpeTables, pat_str: str = SPLIT_PATTERN_STRING):
        # 1. 保存训练产生的三张表，方便后续保存到文件。
        self.vocab = tables.vocab
        self.merges = tables.merges
        self.special_token_to_id = tables.special_token_to_id
        self.pat_str = pat_str
        # 仅从文件加载时记录该文件内容的指纹。
        self.fingerprint: str | None = None

        # 2. tiktoken 的普通词表格式是：bytes -> token_id。
        #    而我们的 vocab 是：token_id -> bytes，所以需要反转。
        #    Special Tokens 必须单独传给 tiktoken，不能混在普通词表里。
        special_ids = set(self.special_token_to_id.values())
        mergeable_ranks = {}

        for token_id, token_bytes in self.vocab.items():
            if token_id not in special_ids:
                mergeable_ranks[token_bytes] = token_id

        # 3. 建立真正负责 Encoding / Decoding 的 tiktoken 对象。
        self.enc = tiktoken.Encoding(
            name="my_byte_bpe",
            pat_str=self.pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_token_to_id,
        )

    def encode_ordinary(self, text: str) -> list[int]:
        """普通编码：即使文本里出现 <|bos|>，也将它当作普通文字。"""
        return self.enc.encode_ordinary(text)

    def encode_special(self, token: str) -> int:
        """查询一个 Special Token 的 ID。"""
        return self.special_token_to_id[token]

    def encode(
        self,
        text: str,
        prepend: str | None = None,
        append: str | None = None,
        allow_special: bool = False,
    ) -> list[int]:
        """编码一段文本；可选识别文本内的特殊 Token，并在首尾添加特殊 Token。"""
        if allow_special:
            ids = self.enc.encode(text, allowed_special="all")
        else:
            ids = self.enc.encode_ordinary(text)

        if prepend is not None:
            ids.insert(0, self.encode_special(prepend))
        if append is not None:
            ids.append(self.encode_special(append))
        return ids

    def encode_batch(
        self,
        texts: list[str],
        prepend: str | None = None,
        append: str | None = None,
        num_threads: int = 8,
        allow_special: bool = False,
    ) -> list[list[int]]:
        """使用 tiktoken 的多线程接口，一次编码多篇文本。"""
        if allow_special:
            batch = self.enc.encode_batch(
                texts, allowed_special="all", num_threads=num_threads
            )
        else:
            batch = self.enc.encode_ordinary_batch(texts, num_threads=num_threads)

        # 对每篇文档分别添加首尾 Special Token。
        prefix = [self.encode_special(prepend)] if prepend is not None else []
        suffix = [self.encode_special(append)] if append is not None else []
        return [prefix + ids + suffix for ids in batch]

    def decode(self, token_ids: list[int]) -> str:
        """Token IDs -> 文本。"""
        return self.enc.decode(token_ids)

    def decode_batch(self, token_ids: list[list[int]], num_threads: int = 8) -> list[str]:
        """使用 tiktoken 原生批量解码，保持顺序和 decode 的 UTF-8 语义。"""
        return self.enc.decode_batch(token_ids, num_threads=num_threads)

    def decode_single_token_bytes(self, token_id: int) -> bytes:
        """查看单个 Token 对应的原始字节（可能不是完整 UTF-8 字符）。"""
        return self.enc.decode_single_token_bytes(token_id)

    def save(self, path: str | Path) -> None:
        """保存训练结果和 Regex。JSON 格式与原版本兼容。"""
        data = {
            "vocab": {str(i): list(b) for i, b in self.vocab.items()},
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
            "special_token_to_id": self.special_token_to_id,
            "pat_str": self.pat_str,
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteLevelBPETokenizer":
        """从 JSON 恢复词表和 tiktoken 编码器，也能加载旧版 JSON。"""
        # 解析词表与计算指纹必须使用同一份文件内容。
        raw_bytes = Path(path).read_bytes()
        data = json.loads(raw_bytes)
        vocab = {int(i): bytes(b) for i, b in data["vocab"].items()}
        merges = {(a, b): new_id for a, b, new_id in data["merges"]}
        specials = data["special_token_to_id"]

        tables = BpeTables(vocab, merges, specials)
        tokenizer = cls(tables, pat_str=data.get("pat_str", SPLIT_PATTERN_STRING))
        tokenizer.fingerprint = hashlib.sha256(raw_bytes).hexdigest()
        return tokenizer
