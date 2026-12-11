# -*- coding: utf-8 -*-
import io, os, sys, time
import numpy as np
sys.path.insert(0, r"D:\Cauliflower-0\src")
from tokenizer import load_tokenizer

SRC = r"D:\Cauliflower-0-data\next\train_v3.txt"
DST = r"D:\Cauliflower-0-data\next\train_v3.bin"
tok = load_tokenizer(r"D:\Cauliflower-0\data\bpe4096.json")
t0 = time.time()
total = 0
with io.open(SRC, encoding="utf-8", errors="ignore") as f, open(DST, "wb") as out:
    while True:
        s = f.read(4_000_000)
        if not s:
            break
        ids = tok.tok.encode(s).ids
        out.write(np.asarray(ids, dtype=np.uint16).tobytes())
        total += len(ids)
        if total % 100_000_000 < 4_000_000:
            print("tokens:", total, "GB:", round(os.path.getsize(DST)/1e9, 2),
                  "min:", round((time.time()-t0)/60, 1), flush=True)
print("DONE tokens:", total, "GB:", round(os.path.getsize(DST)/1e9, 2), flush=True)
