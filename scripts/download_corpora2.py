# -*- coding: utf-8 -*-
"""Download conversation-ish corpora to D: with disk guard."""
import os, shutil, subprocess, time

ROOT = r"D:\Cauliflower-0-data\corpora2"
MIN_FREE_GB = 20
os.makedirs(ROOT, exist_ok=True)

def free_gb():
    return shutil.disk_usage("D:\\").free / 1e9

def curl(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 1_000_000:
        print("skip", os.path.basename(dst), flush=True)
        return True
    if free_gb() < MIN_FREE_GB:
        print("LOW DISK", round(free_gb(), 1), flush=True)
        return False
    print("download", os.path.basename(dst), flush=True)
    r = subprocess.run(["curl.exe", "-sSL", "--retry", "3", "--max-time", "3600", "-o", dst, url])
    if r.returncode != 0 or not os.path.exists(dst):
        print("  FAILED", flush=True)
        return False
    print("  %.1f MB" % (os.path.getsize(dst) / 1e6), flush=True)
    return True

from huggingface_hub import hf_hub_download

jobs = [
    ("opensubtitles", "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/en.txt.gz", "opensubtitles_en.txt.gz"),
]
for folder, url, name in jobs:
    d = os.path.join(ROOT, folder)
    os.makedirs(d, exist_ok=True)
    curl(url, os.path.join(d, name))

# Gutenberg (public domain books)
try:
    d = os.path.join(ROOT, "books")
    os.makedirs(d, exist_ok=True)
    p = hf_hub_download("sedthh/gutenberg_english", "gutenberg_english_train.parquet",
                        repo_type="dataset", local_dir=d)
    print("gutenberg", round(os.path.getsize(p) / 1e6), "MB", flush=True)
except Exception as e:
    print("gutenberg failed:", str(e)[:150], flush=True)

# StackExchange Q&A
try:
    d = os.path.join(ROOT, "stackexchange")
    os.makedirs(d, exist_ok=True)
    p = hf_hub_download("lvwerra/stack-exchange-paired", "data/train-00000-of-00001.parquet",
                        repo_type="dataset", local_dir=d)
    print("stackexchange", round(os.path.getsize(p) / 1e6), "MB", flush=True)
except Exception as e:
    print("stackexchange failed:", str(e)[:150], flush=True)

total = 0
for root, dirs, files in os.walk(ROOT):
    for f in files:
        total += os.path.getsize(os.path.join(root, f))
print("total GB:", round(total / 1e9, 2), "| free GB:", round(free_gb(), 1), flush=True)
