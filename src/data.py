"""Dataset utilities: one flat token stream -> (x, y) training pairs."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class TokenDataset(Dataset):
    """Every position is a training example.

    x = ids[i : i+block_size]        (the context)
    y = ids[i+1 : i+block_size+1]    (the same sequence shifted by one)

    So the model learns: given these 256 tokens, what comes next?  Note that
    this means we re-use each token about block_size times across samples;
    that is normal for language modeling, not a bug.
    """

    def __init__(self, ids: np.ndarray, block_size: int):
        assert ids.dtype == np.uint16 or ids.dtype == np.int32, ids.dtype
        self.ids = torch.from_numpy(ids)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.ids) - self.block_size - 1

    def __getitem__(self, i: int):
        chunk = self.ids[i : i + self.block_size + 1].long()
        return chunk[:-1], chunk[1:]


def split_ids(ids: np.ndarray, val_frac: float = 0.05):
    n = len(ids)
    n_val = int(n * val_frac)
    return ids[:-n_val], ids[-n_val:]


def get_batch(dataset: TokenDataset, batch_size: int, device: str):
    """Random batch. Used by the lightweight training loop (no DataLoader)."""
    idx = torch.randint(0, len(dataset), (batch_size,))
    xs, ys = [], []
    for i in idx.tolist():
        x, y = dataset[i]
        xs.append(x)
        ys.append(y)
    x = torch.stack(xs).to(device, non_blocking=True)
    y = torch.stack(ys).to(device, non_blocking=True)
    return x, y


def iter_batches(dataset: TokenDataset, batch_size: int, device: str, seed=None):
    """Sequential-ish batches via a shuffled index list (one epoch)."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    order = torch.randperm(len(dataset), generator=g)
    for start in range(0, len(order), batch_size):
        sel = order[start : start + batch_size]
        xs, ys = [], []
        for i in sel.tolist():
            x, y = dataset[i]
            xs.append(x)
            ys.append(y)
        yield torch.stack(xs).to(device, non_blocking=True), torch.stack(ys).to(device, non_blocking=True)


def encode_file_to_u16(path: str, tokenizer, dtype=np.uint16) -> np.ndarray:
    """Read a UTF-8 text file, tokenize, return a compact array."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    ids = np.array(tokenizer.encode(text), dtype=dtype)
    return ids


class FastBatcher:
    """Random (x, y) batches from one flat token array, without a DataLoader.

    We build all windows once as a view (unfold), then index into it. No copies
    of the corpus are made, and no worker processes are needed (Windows spawn
    overhead would dominate at this model size).
    """

    def __init__(self, ids: np.ndarray, block_size: int, device: str):
        t = torch.from_numpy(ids)
        self.windows = t.unfold(0, block_size + 1, 1)  # (N-block, block+1)
        self.block_size = block_size
        self.device = device

    def __len__(self):
        return len(self.windows)

    def batch(self, batch_size: int):
        ix = torch.randint(0, len(self.windows), (batch_size,))
        chunk = self.windows[ix].long().to(self.device, non_blocking=True)
        return chunk[:, :-1], chunk[:, 1:]
