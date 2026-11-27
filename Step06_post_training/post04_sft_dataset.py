"""每条对话一个样本，右填充、next-token shift、Assistant-only labels。"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus


class SFTDataset(Dataset):
    def __init__(self, prefix, context_length, pad_id, *, shuffle_seed=None):
        self.prefix = Path(prefix).resolve()
        self.context_length = context_length
        self.pad_id = pad_id
        self.corpus = IndexedTokenCorpus(self.prefix)
        self.mask = self._open_mask()
        self.order = (None if shuffle_seed is None else
                      np.random.default_rng(shuffle_seed).permutation(len(self.corpus)))

    def _open_mask(self):
        mask = np.memmap(f"{self.prefix}.mask.bin", dtype=np.uint8, mode="r")
        if len(mask) != self.corpus.num_tokens:
            raise ValueError("Mask length mismatch")
        return mask

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("mask")
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.mask = self._open_mask()

    def __len__(self):
        return len(self.corpus)

    def __getitem__(self, index):
        doc_id = int(self.order[index]) if self.order is not None else index
        ids = self.corpus.get_document(doc_id)
        start, end = map(int, self.corpus.offsets[doc_id:doc_id + 2])
        mask = self.mask[start:end]
        n = len(ids) - 1
        if not 0 < n <= self.context_length or not np.any(mask[1:]) or np.any(mask > 1):
            raise ValueError("Invalid SFT sample")
        x = torch.full((self.context_length,), self.pad_id, dtype=torch.long)
        y = torch.full((self.context_length,), -100, dtype=torch.long)
        x[:n] = torch.from_numpy(ids[:-1].astype(np.int64))
        targets = torch.from_numpy(ids[1:].astype(np.int64))
        y[:n] = targets.masked_fill(~torch.from_numpy(mask[1:].astype(bool)), -100)
        return x, y
