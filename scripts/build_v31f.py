# -*- coding: utf-8 -*-
"""Build V3.1 corpus excluding all-zero 512-token blocks from sources."""
import os, time
import numpy as np

SRC = [
    (r"D:/Cauliflower-0-data/next/train_v3.bin", None),
    (r"D:/Cauliflower-0-data/corpora2/bin/subtitles.bin", 2_110_000_000),
    (r"D:/Cauliflower-0-data/corpora2/bin/stackexchange.bin", 488_000_000),
    (r"D:/Cauliflower-0-data/corpora2/bin/books.bin", 90_000_000),
    (r"C:/Cauliflower-0-data/v31/c4_extra.bin", None),
    (r"C:/Cauliflower-0-data/v31/behaviour_v4.bin", None),
]
TMP = r"C:/Cauliflower-0-data/v31/train_v31f_tmp.bin"
BLOCK = 512
CHUNK = 1 << 20
rng = np.random.default_rng(1337)

maps, plans = [], []
for path, cap in SRC:
    n = os.path.getsize(path) // 2
    m = np.memmap(path, dtype=np.uint16, mode="r")
    maps.append(m)
    nb = n // BLOCK
    z = np.zeros(nb, dtype=bool)
    step = 200_000
    for s in range(0, nb, step):
        e = min(nb, s + step)
        z[s:e] = ~np.any(m[s*BLOCK:e*BLOCK].reshape(-1, BLOCK), axis=1)
    nz = np.nonzero(z)[0]
    print(os.path.basename(path), "tokens", n, "zero blocks", len(nz), flush=True)
    # build usable intervals (token ranges) excluding zero blocks
    intervals = []
    if len(nz) == 0:
        intervals = [(0, n)]
    else:
        prev = 0
        # merge zero blocks into runs
        runs = []
        start = nz[0]; last = nz[0]
        for b in nz[1:]:
            if b == last + 1:
                last = b
            else:
                runs.append((start, last)); start = b; last = b
        runs.append((start, last))
        for a, b in runs:
            if a * BLOCK > prev:
                intervals.append((prev, a * BLOCK))
            prev = (b + 1) * BLOCK
        if prev < n:
            intervals.append((prev, n))
    use = 0 if cap is None else cap
    chunks = []
    for a, b in intervals:
        off = a
        while off < b and (use == 0 or use > 0):
            ln = min(CHUNK, b - off)
            if use > 0 and ln > use:
                ln = use
            chunks.append((off, ln))
            off += ln
            if use > 0:
                use -= ln
                if use == 0:
                    break
    plans.append({"path": path, "chunks": chunks, "tokens": sum(c[1] for c in chunks)})
    print("  planned tokens", round(plans[-1]["tokens"]/1e9, 3), "B", flush=True)

total = sum(p["tokens"] for p in plans)
print("total planned", round(total/1e9, 3), "B", flush=True)
all_chunks = []
for si, p in enumerate(plans):
    for off, ln in p["chunks"]:
        all_chunks.append((si, off, ln))
rng.shuffle(all_chunks)
written = 0
with open(TMP, "wb") as f:
    for i, (si, off, ln) in enumerate(all_chunks):
        f.write(maps[si][off:off+ln].tobytes())
        written += ln
        if i % 400 == 0:
            print("written", round(written/1e9, 2), "B", flush=True)
        if i % 100 == 0:
            time.sleep(0.05)
print("done", round(os.path.getsize(TMP)/1e9, 3), "GB", flush=True)
