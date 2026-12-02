"""Write the project's Token stream and document offsets."""
import json
from pathlib import Path
import shutil

import numpy as np

from .data03_indexed_corpus import IndexedTokenCorpus


class TokenBinWriter:
    def __init__(self, output_prefix, dtype="uint32", tokenizer_sha256=None):
        if dtype not in ("uint16", "uint32"):
            raise ValueError("dtype 只能是 uint16 或 uint32")
        prefix = Path(output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        self.bin_path = Path(f"{prefix}.bin")
        self.offsets_path = Path(f"{prefix}.offsets.bin")
        self.meta_path = Path(f"{prefix}.meta.json")
        self.meta_path.unlink(missing_ok=True)

        self.dtype_name = dtype
        self.dtype = np.dtype("<u2" if dtype == "uint16" else "<u4")
        self.max_token_id = np.iinfo(self.dtype).max
        self.tokenizer_sha256 = tokenizer_sha256
        self.num_tokens = 0
        self.num_documents = 0
        self.closed = False
        self.bin_file = self.bin_path.open("wb")
        try:
            self.offsets_file = self.offsets_path.open("wb")
        except OSError:
            self.bin_file.close()
            self.bin_path.unlink(missing_ok=True)
            raise
        np.array([0], dtype="<u8").tofile(self.offsets_file)

    def append_document(self, token_ids):
        if self.closed:
            raise ValueError("文件已经关闭")
        if len(token_ids) == 0:
            return
        ids = np.asarray(token_ids)
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Token IDs 必须是一维整数数组")
        if ids.min() < 0 or ids.max() > self.max_token_id:
            raise ValueError("Token ID 超出 dtype 的范围")

        ids.astype(self.dtype, copy=False).tofile(self.bin_file)
        self.num_tokens += len(ids)
        self.num_documents += 1
        np.array([self.num_tokens], dtype="<u8").tofile(self.offsets_file)

    def append_shard(self, prefix):
        """Append validated files in bulk, shifting offsets into the combined stream."""
        if self.closed:
            raise ValueError("文件已经关闭")
        shard = IndexedTokenCorpus(prefix)
        if shard.tokens.dtype != self.dtype or shard.tokenizer_sha256 != self.tokenizer_sha256:
            raise ValueError(f"Encoded shard dtype or Tokenizer mismatch: {prefix}")
        with Path(f"{prefix}.bin").open("rb") as stream:
            shutil.copyfileobj(stream, self.bin_file, length=8 * 1024 * 1024)
        (shard.offsets[1:] + self.num_tokens).astype("<u8").tofile(self.offsets_file)
        self.num_tokens += shard.num_tokens
        self.num_documents += shard.num_documents

    def close(self):
        if self.closed:
            return
        self.bin_file.close()
        self.offsets_file.close()
        self.closed = True
        metadata = dict(dtype=self.dtype_name, offsets_dtype="uint64", byte_order="little",
                        num_tokens=self.num_tokens, num_documents=self.num_documents,
                        tokenizer_sha256=self.tokenizer_sha256)
        self.meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.close()
        else:
            self.bin_file.close()
            self.offsets_file.close()
            self.closed = True
            self.meta_path.unlink(missing_ok=True)
            self.bin_path.unlink(missing_ok=True)
            self.offsets_path.unlink(missing_ok=True)
