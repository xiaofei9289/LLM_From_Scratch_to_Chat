"""每条对话一个样本，右填充、next-token shift、Assistant-only labels。"""
from pathlib import Path
from numbers import Integral

import numpy as np
import torch
from torch.utils.data import Dataset
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus


class SFTDataset(Dataset):
    def __init__(self, prefix, context_length, pad_id, *, shuffle_seed=None, vocab_size=None):
        if type(context_length) is not int or context_length < 1:
            raise ValueError("context_length must be a positive integer")
        if vocab_size is not None and (type(vocab_size) is not int or vocab_size < 1):
            raise ValueError("vocab_size must be a positive integer")
        if (isinstance(pad_id, bool) or not isinstance(pad_id, Integral) or not 0 <= pad_id < 2**32
                or (vocab_size is not None and pad_id >= vocab_size)):
            raise ValueError("Invalid pad_id")
        self.vocab_size = vocab_size
        self.prefix = Path(prefix).resolve()
        self.context_length = context_length
        self.pad_id = pad_id
        self.corpus = IndexedTokenCorpus(self.prefix)
        self.mask = self._open_mask()
        self.order = (None if shuffle_seed is None else
                      np.random.default_rng(shuffle_seed).permutation(len(self.corpus)))

    def _open_mask(self):
        path = Path(f"{self.prefix}.mask.bin")
        if path.stat().st_size != self.corpus.num_tokens:
            raise ValueError("Mask length mismatch")
        return (np.memmap(path, dtype=np.uint8, mode="r") if self.corpus.num_tokens
                else np.empty(0, dtype=np.uint8))

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("mask")
        state.pop("corpus")
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.corpus = IndexedTokenCorpus(self.prefix)
        self.mask = self._open_mask()

    def __len__(self):
        return len(self.corpus)

    def __getitem__(self, index):
        if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(self):
            raise IndexError("SFT sample index out of range or invalid type")
        doc_id = int(self.order[index]) if self.order is not None else int(index)
        start, end = self.corpus.document_bounds(doc_id)
        ids = self.corpus.tokens[start:end]
        mask = self.mask[start:end]
        n = len(ids) - 1
        if (not 0 < n <= self.context_length or len(mask) != len(ids) or mask[0] != 0
                or not np.any(mask[1:]) or np.any(mask > 1)
                or (self.vocab_size is not None and ids.max() >= self.vocab_size)):
            raise ValueError("Invalid SFT sample")
        x = torch.full((self.context_length,), self.pad_id, dtype=torch.long)
        y = torch.full((self.context_length,), -100, dtype=torch.long)
        x[:n] = torch.from_numpy(ids[:-1].astype(np.int64))
        targets = torch.from_numpy(ids[1:].astype(np.int64))
        y[:n] = targets.masked_fill(~torch.from_numpy(mask[1:].astype(bool)), -100)
        return x, y
