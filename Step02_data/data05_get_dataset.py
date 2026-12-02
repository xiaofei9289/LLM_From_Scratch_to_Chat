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

        meta = json.loads((folder / f"{self.prefix}_index_meta.json").read_text(encoding="utf-8"))
        if meta["context_length"] != self.context_length:
            raise ValueError("Index context_length differs from the model context_length.")
        self.document_idx = np.load(folder / f"{self.prefix}_document_idx.npy", mmap_mode="r")
        self.sample_idx = np.load(folder / f"{self.prefix}_sample_idx.npy", mmap_mode="r")
        self.shuffle_idx = np.load(folder / f"{self.prefix}_shuffle_idx.npy", mmap_mode="r")

        # 只检查索引头部，避免扫描或复制大型 Memmap。
        if (self.document_idx.ndim != 1 or self.shuffle_idx.ndim != 1
                or any(idx.dtype.kind not in "iu" for idx in
                       (self.document_idx, self.sample_idx, self.shuffle_idx))):
            raise ValueError("Index 必须使用整数类型，Document/Shuffle Index 必须为一维")

        if self.sample_idx.shape != (len(self.shuffle_idx) + 1, 2):
            raise ValueError("Sample Index 与 Shuffle Index 不匹配")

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

        tokens = np.empty(self.context_length + 1, dtype=np.int64)
        cursor = 0
        # 终点本身是 labels 的最后一个 Token，因此最后一段包含 end_offset。
        for position in range(int(start_doc), int(end_doc) + 1):
            document = self.corpus.get_document(int(self.document_idx[position]))
            start = int(start_offset) if position == start_doc else 0
            end = int(end_offset) + 1 if position == end_doc else len(document)
            size = end - start
            if not 0 <= start < end <= len(document) or cursor + size > len(tokens):
                raise ValueError("Token 数量不正确，请检查索引")
            tokens[cursor:cursor + size] = document[start:end]
            cursor += size
        if cursor != len(tokens):
            raise ValueError("Token 数量不正确，请检查索引")
        tensor = torch.from_numpy(tokens)
        return tensor[:-1], tensor[1:]
