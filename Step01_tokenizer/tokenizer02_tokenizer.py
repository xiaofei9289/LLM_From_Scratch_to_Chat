"""词表落盘和身份校验，编解码交给 tiktoken。"""

import hashlib
import json
from pathlib import Path

import tiktoken

from .tokenizer01_bpe_core import SPLIT_PATTERN_STRING


class ByteLevelBPETokenizer:
    FORMAT = "byte_bpe_v1"

    def __init__(self, vocab, special_token_to_id, pat_str=SPLIT_PATTERN_STRING):
        self.vocab = vocab
        self.special_token_to_id = special_token_to_id
        self.pat_str = pat_str
        self.fingerprint = None

        special_ids = set(special_token_to_id.values())
        self.encoding = tiktoken.Encoding(
            name=self.FORMAT,
            pat_str=pat_str,
            mergeable_ranks={token: rank for rank, token in vocab.items() if rank not in special_ids},
            special_tokens=special_token_to_id,
        )

    def encode_ordinary(self, text):
        return self.encoding.encode_ordinary(text)

    def encode_special(self, token):
        return self.special_token_to_id[token]

    def encode_batch(self, texts, *, num_threads=8):
        return self.encoding.encode_ordinary_batch(texts, num_threads=num_threads)

    def decode(self, token_ids):
        return self.encoding.decode(token_ids)

    def decode_batch(self, rows):
        return self.encoding.decode_batch(rows)

    def decode_single_token_bytes(self, token_id):
        return self.encoding.decode_single_token_bytes(token_id)

    def save(self, path):
        special_ids = set(self.special_token_to_id.values())
        data = {
            "format": self.FORMAT,
            "pat_str": self.pat_str,
            "ranks": [self.vocab[i].hex() for i in range(len(self.vocab)) if i not in special_ids],
            "special_token_to_id": self.special_token_to_id,
        }
        raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        Path(path).write_bytes(raw)
        self.fingerprint = hashlib.sha256(raw).hexdigest()

    @classmethod
    def read_file(cls, path):
        """Parse and fingerprint exactly the same bytes."""
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        if data.get("format") != cls.FORMAT:
            raise ValueError("Unsupported tokenizer format. Train a new tokenizer.")
        end = len(data["ranks"])
        specials = data["special_token_to_id"]
        if set(specials.values()) != set(range(end, end + len(specials))):
            raise ValueError("Special token IDs must follow the ordinary vocabulary")
        return data, hashlib.sha256(raw).hexdigest()

    @classmethod
    def load(cls, path):
        data, fingerprint = cls.read_file(path)
        vocab = {i: bytes.fromhex(token) for i, token in enumerate(data["ranks"])}
        specials = data["special_token_to_id"]
        vocab.update({i: token.encode("utf-8") for token, i in specials.items()})
        tokenizer = cls(vocab, specials, data["pat_str"])
        tokenizer.fingerprint = fingerprint
        return tokenizer
