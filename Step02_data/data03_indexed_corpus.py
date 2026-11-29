"""通过 NumPy Memmap 按需读取 Token Bin 和文档边界。"""

import json
from pathlib import Path

import numpy as np


class IndexedTokenCorpus:
    def __init__(self, prefix: str | Path):
        # DataLoader 的 spawn Worker 可据此重新打开 Memmap。
        self.prefix = Path(prefix).resolve()
        bin_path = Path(f"{self.prefix}.bin")
        offsets_path = Path(f"{self.prefix}.offsets.bin")
        meta_path = Path(f"{self.prefix}.meta.json")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        if meta["dtype"] == "uint16":
            token_dtype = np.dtype("<u2")
        elif meta["dtype"] == "uint32":
            token_dtype = np.dtype("<u4")
        else:
            raise ValueError("不支持的 Token dtype")

        self.num_tokens = meta["num_tokens"]
        self.num_documents = meta["num_documents"]
        if (type(self.num_tokens) is not int or self.num_tokens < 0
                or type(self.num_documents) is not int or self.num_documents < 0):
            raise ValueError("Metadata 中的 Token 或文档数量无效")

        # 先检查文件字节数，再打开 Memmap；空 Token 文件也必须真实存在且长度正确。
        expected_bin_bytes = self.num_tokens * token_dtype.itemsize
        expected_offsets_bytes = (self.num_documents + 1) * np.dtype("<u8").itemsize
        if bin_path.stat().st_size != expected_bin_bytes:
            raise ValueError("Token 文件大小与 metadata 不一致")
        if offsets_path.stat().st_size != expected_offsets_bytes:
            raise ValueError("Offsets 文件大小与 metadata 不一致")

        if self.num_tokens == 0:
            self.tokens = np.empty(0, dtype=token_dtype)
        else:
            self.tokens = np.memmap(bin_path, dtype=token_dtype, mode="r")

        self.offsets = np.memmap(
            offsets_path,
            dtype="<u8",
            mode="r",
            shape=(self.num_documents + 1,),
        )

        # Offsets 必须覆盖完整 Token 文件，且每篇文档至少有一个 Token。
        if self.offsets[0] != 0 or self.offsets[-1] != self.num_tokens:
            raise ValueError("Offsets 起止位置与 Token 文件不一致")
        if np.any(self.offsets[1:] <= self.offsets[:-1]):
            raise ValueError("Offsets 必须严格递增")

    def __len__(self) -> int:
        return self.num_documents

    def document_length(self, doc_id: int) -> int:
        if not 0 <= doc_id < len(self):
            raise IndexError("文档 ID 超出范围")

        start = int(self.offsets[doc_id])
        end = int(self.offsets[doc_id + 1])
        return end - start

    def get_document(self, doc_id: int) -> np.ndarray:
        self.document_length(doc_id)
        start = int(self.offsets[doc_id])
        end = int(self.offsets[doc_id + 1])
        return self.tokens[start:end]

    def get_document_slice(
        self,
        doc_id: int,
        start: int,
        end: int,
    ) -> np.ndarray:
        length = self.document_length(doc_id)
        if not 0 <= start <= end <= length:
            raise ValueError("文档切片范围无效")

        doc_start = int(self.offsets[doc_id])
        return self.tokens[doc_start + start : doc_start + end]
