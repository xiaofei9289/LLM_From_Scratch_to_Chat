
import json
from pathlib import Path

import numpy as np


class TokenBinWriter:

    # 1. 初始化：创建三个输出文件
    def __init__(
        self,
        output_prefix: str | Path,
        dtype: str = "uint32",
        tokenizer_sha256: str | None = None,
    ):

        if dtype not in ("uint16", "uint32"):
            raise ValueError("dtype 只能是 uint16 或 uint32")

        prefix = Path(output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)

        self.bin_path = Path(f"{prefix}.bin")
        self.offsets_path = Path(f"{prefix}.offsets.bin")
        self.meta_path = Path(f"{prefix}.meta.json")

        # 防止上一次运行的旧 metadata 被误用
        self.meta_path.unlink(missing_ok=True)

        self.dtype_name = dtype
        self.dtype = np.dtype(
            "<u2" if dtype == "uint16" else "<u4"
        )
        self.max_token_id = np.iinfo(self.dtype).max
        self.tokenizer_sha256 = tokenizer_sha256

        # wb：以二进制写入模式创建文件
        self.bin_file = open(self.bin_path, "wb")
        self.offsets_file = open(self.offsets_path, "wb")

        # 初始化统计信息
        self.num_tokens = 0
        self.num_documents = 0
        self.closed = False

        # 第一个文档从位置 0 开始
        np.array([0], dtype="<u8").tofile(
            self.offsets_file
        )

    # 2. 逐篇写入 Token IDs
    def append_document(
        self,
        token_ids: list[int],
    ) -> None:

        if self.closed:
            raise ValueError("文件已经关闭")

        if not token_ids:
            return

        # Python list 转成 NumPy array
        values = np.asarray(token_ids)

        # 检查 Token IDs 是否合法
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError("Token IDs 必须是整数")

        if values.min() < 0 or values.max() > self.max_token_id:
            raise ValueError("Token ID 超出 dtype 的范围")

        # 写入 Token IDs
        values.astype(self.dtype).tofile(
            self.bin_file
        )

        # 更新总 Token 数
        self.num_tokens += len(values)

        # 更新文档数量
        self.num_documents += 1

        # 保存当前文档的结束位置
        np.array(
            [self.num_tokens],
            dtype="<u8",
        ).tofile(self.offsets_file)

    # 3. 关闭文件并保存 metadata
    def close(self) -> None:

        if self.closed:
            return

        self.bin_file.close()
        self.offsets_file.close()
        self.closed = True

        metadata = {
            "dtype": self.dtype_name,
            "offsets_dtype": "uint64",
            "byte_order": "little",
            "num_tokens": self.num_tokens,
            "num_documents": self.num_documents,
            "tokenizer_sha256": self.tokenizer_sha256,
        }

        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    # 4. 支持 with 自动管理文件
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):

        if exc_type is None:
            self.close()

        else:
            # 发生错误时删除不完整的文件
            self.bin_file.close()
            self.offsets_file.close()
            self.closed = True

            self.bin_path.unlink(missing_ok=True)
            self.offsets_path.unlink(missing_ok=True)
