# -*- coding: utf-8 -*-
import hashlib, os, sys
import numpy as np

def sha(p, label):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b: break
            h.update(b)
    print(label, "sha256", h.hexdigest(), flush=True)

def zero_blocks(p, label, block=512, max_report=5):
    n = os.path.getsize(p) // 2
    m = np.memmap(p, dtype=np.uint16, mode="r")
    nb = n // block
    z = np.zeros(nb, dtype=np.uint8)
    for i in range(nb):
        if i % 200000 == 0 and i:
            print(label, "scan", round(i*block/1e9,2), "B", flush=True)
        b = m[i*block:(i+1)*block]
        z[i] = 1 if not np.any(b) else 0
    idx = np.nonzero(z)[0]
    print(label, "tokens", n, "zero blocks", len(idx), "zero tokens", len(idx)*block, flush=True)
    for i in idx[:max_report]:
        print("  block", i, "token offset", int(i*block), "byte offset", int(i*block*2), flush=True)
    return n, len(idx)

TRAIN = r"C:/Cauliflower-0-data/v31/train_v31b.bin"
VAL = r"C:/Cauliflower-0-data/v31/val_v31.bin"
sha(TRAIN, "train_v31b")
zero_blocks(TRAIN, "train_v31b")
zero_blocks(VAL, "val_v31")
for name in ["subtitles.bin", "stackexchange.bin", "books.bin"]:
    p = os.path.join(r"D:/Cauliflower-0-data/corpora2/bin", name)
    if os.path.exists(p):
        zero_blocks(p, name)
for name in ["train_v3.bin"]:
    p = os.path.join(r"D:/Cauliflower-0-data/next", name)
    if os.path.exists(p):
        zero_blocks(p, name)
for name in ["c4_extra.bin", "behaviour_v4.bin"]:
    p = os.path.join(r"C:/Cauliflower-0-data/v31", name)
    if os.path.exists(p):
        zero_blocks(p, name)
