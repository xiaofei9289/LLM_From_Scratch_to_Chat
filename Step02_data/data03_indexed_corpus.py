
import json
from pathlib import Path

import numpy as np


class IndexedTokenCorpus:

    # 1. 初始化：打开已经保存的 Token 文件
    def __init__(self, prefix: str | Path):

        # 保存路径：DataLoader 的 spawn Worker 可以据此重新打开 Memmap。
        self.prefix = Path(prefix).resolve()
        prefix = self.prefix

        bin_path = Path(f"{prefix}.bin")
        offsets_path = Path(f"{prefix}.offsets.bin")
        meta_path = Path(f"{prefix}.meta.json")

        # 读取数据集的基本信息
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        # 确定 Token ID 的数据类型
        if meta["dtype"] == "uint16":
            token_dtype = "<u2"

        elif meta["dtype"] == "uint32":
            token_dtype = "<u4"

        else:
            raise ValueError("不支持的 Token dtype")

        self.num_tokens = meta["num_tokens"]
        self.num_documents = meta["num_documents"]

        # 使用 Memmap 打开 Token 文件
        if self.num_tokens == 0:
            self.tokens = np.empty(0, dtype=token_dtype)
        else:
            self.tokens = np.memmap(
                bin_path,
                dtype=token_dtype,
                mode="r",
            )

        # 使用 Memmap 打开文档边界文件
        self.offsets = np.memmap(
            offsets_path,
            dtype="<u8",
            mode="r",
        )

        # 检查文件长度是否与 metadata 一致
        if len(self.tokens) != self.num_tokens:
            raise ValueError("Token 数量与 metadata 不一致")

        if len(self.offsets) != self.num_documents + 1:
            raise ValueError("Offsets 数量与 metadata 不一致")

    # 2. 获取文档总数
    def __len__(self) -> int:
        return self.num_documents

    # 3. 获取指定文档的 Token 数量
    def document_length(self, doc_id: int) -> int:

        if not 0 <= doc_id < len(self):
            raise IndexError("文档 ID 超出范围")

        start = int(self.offsets[doc_id])
        end = int(self.offsets[doc_id + 1])

        return end - start

    # 4. 读取一整篇文档
    def get_document(self, doc_id: int) -> np.ndarray:

        self.document_length(doc_id)

        start = int(self.offsets[doc_id])
        end = int(self.offsets[doc_id + 1])

        return self.tokens[start:end]

    # 5. 读取文档中的一部分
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

        return self.tokens[
            doc_start + start : doc_start + end
        ]
