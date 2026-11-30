"""基于 IndexedTokenCorpus 和训练索引构建 GPTDataset。"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data03_indexed_corpus import IndexedTokenCorpus


class GPTDataset(Dataset):

    # 1. 初始化：加载语料和三个索引
    def __init__(
        self,
        corpus,
        index_dir: str | Path,
        context_length: int,
        prefix: str = "train",
    ):

        if context_length <= 0:
            raise ValueError("context_length 必须大于 0")

        self.corpus_prefix = corpus.prefix
        self.index_dir = Path(index_dir).resolve()
        self.prefix = prefix
        self.corpus = corpus
        self.context_length = context_length

        self._open_indices()

    def _open_indices(self):
        """打开三个索引，不把整个索引文件读入内存。"""
        folder = self.index_dir

        # 新索引直接检查构建时使用的 context_length。
        meta_path = folder / f"{self.prefix}_index_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["context_length"] != self.context_length:
                raise ValueError(
                    f"{self.prefix}: 索引 context_length={meta['context_length']}，"
                    f"模型 context_length={self.context_length}。请重新构建索引。"
                )

        # 加载三个索引
        self.document_idx = np.load(
            folder / f"{self.prefix}_document_idx.npy",
            mmap_mode="r",
        )

        self.sample_idx = np.load(
            folder / f"{self.prefix}_sample_idx.npy",
            mmap_mode="r",
        )

        self.shuffle_idx = np.load(
            folder / f"{self.prefix}_shuffle_idx.npy",
            mmap_mode="r",
        )

        # 只检查索引头部，避免扫描或复制大型 Memmap。
        if (self.document_idx.ndim != 1 or self.shuffle_idx.ndim != 1
                or any(idx.dtype.kind not in "iu" for idx in
                       (self.document_idx, self.sample_idx, self.shuffle_idx))):
            raise ValueError("Index 必须使用整数类型，Document/Shuffle Index 必须为一维")

        if self.sample_idx.shape != (len(self.shuffle_idx) + 1, 2):
            raise ValueError("Sample Index 与 Shuffle Index 不匹配")

        # 旧索引没有 metadata：读取一个样本，提前检查实际长度。
        # 不修改旧文件，因此已有 Checkpoint 的 Dataset 指纹仍然有效。
        if not meta_path.exists():
            self[0]

    # spawn Worker 只接收路径和配置，不复制 Memmap 的全部数据。
    def __getstate__(self):
        return {
            "corpus_prefix": self.corpus_prefix,
            "index_dir": self.index_dir,
            "context_length": self.context_length,
            "prefix": self.prefix,
        }

    def __setstate__(self, state):
        # Worker 反序列化时，重新打开语料和索引文件。
        corpus = IndexedTokenCorpus(state["corpus_prefix"])
        self.__init__(
            corpus,
            state["index_dir"],
            state["context_length"],
            state["prefix"],
        )

    # 2. 返回训练样本数量
    def __len__(self) -> int:
        return len(self.shuffle_idx)

    # 3. 根据样本编号，构造 input_ids 和 labels
    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if not 0 <= index < len(self):
            raise IndexError("样本索引超出范围")

        # 第一步：找到真正的样本编号
        sample_id = int(self.shuffle_idx[index])
        if not 0 <= sample_id < len(self):
            raise IndexError("Shuffle Index 中的样本编号超出范围")

        # 第二步：取得样本起点与终点
        start_doc, start_offset = self.sample_idx[sample_id]
        end_doc, end_offset = self.sample_idx[sample_id + 1]
        if not 0 <= start_doc <= end_doc < len(self.document_idx):
            raise IndexError("Sample Index 中的文档位置超出范围或顺序无效")

        parts = []

        # 第三步：从对应的文档读取 Token
        for doc_pos in range(int(start_doc), int(end_doc) + 1):

            doc_id = int(self.document_idx[doc_pos])
            doc_length = self.corpus.document_length(doc_id)

            # 第一篇文档从指定位置开始
            start = int(start_offset) if doc_pos == start_doc else 0

            # 最后一篇包含结束位置的 Token
            end = int(end_offset) + 1 if doc_pos == end_doc else doc_length

            part = self.corpus.get_document_slice(
                doc_id, start, end
            )

            parts.append(part)

        # 第四步：直接合并 NumPy 切片，转换为可写的 int64 数组。
        # 不创建逐 Token 的 Python int，也不把只读 Memmap 交给 Tensor。
        tokens = np.concatenate(parts, dtype=np.int64)
        if len(tokens) != self.context_length + 1:
            raise ValueError("Token 数量不正确，请检查索引")

        # 第五步：Tensor 共享新数组的内存，避免再次复制。
        tokens = torch.from_numpy(tokens)

        # 第六步：构造 Next-Token Prediction
        input_ids = tokens[:-1]
        labels = tokens[1:]

        return input_ids, labels
