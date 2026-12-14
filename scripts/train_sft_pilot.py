# -*- coding: utf-8 -*-
"""SFT pilot on V3 with 30k open samples + 20% pretrain replay."""
import json, os, random, sys, time
os.environ.setdefault("HF_HOME", r"C:/Users/user/hf_cache")
import numpy as np
import torch
import torch.nn.functional as F

HERE = r"C:/Cauliflower-0"
sys.path.insert(0, os.path.join(HERE, "src"))
from model import Cauliflower, ModelConfig
from tokenizer import load_tokenizer

CKPT = r"D:\Cauliflower 1 V3\ckpt_best.pt"
DATA = os.path.join(HERE, "data", "sft_pilot.jsonl")
REPLAY = r"D:\Cauliflower-0-data\next\train_v3.bin"
OUT = os.path.join(HERE, "runs_sft", "ckpt_sft_pilot.pt")
DEV = "cuda"
NL = chr(10)
BLOCK = 512
BATCH = 2
ACCUM = 8
LR = 1e-5
EPOCHS = 1
REPLAY_RATIO = 0.2

tok = load_tokenizer(os.path.join(HERE, "data", "bpe4096.json"))
EOS = tok.eot_id
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg = ModelConfig(**ck["model_config"])
model = Cauliflower(cfg)
model.load_state_dict(ck["model"])
model.to(DEV)
model_config = ck["model_config"]
del ck
import gc; gc.collect(); torch.cuda.empty_cache()

rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
random.seed(1337); random.shuffle(rows)
n_val = max(500, int(len(rows) * 0.05))
val_rows, train_rows = rows[:n_val], rows[n_val:]
print("train", len(train_rows), "val", len(val_rows), flush=True)

def encode_pair(r):
    p = tok.encode("User: " + r["user"].strip() + NL + "Assistant: ")[:BLOCK // 2]
    room = max(8, BLOCK - len(p) - 1)
    a = tok.encode(" " + r["assistant"].strip())[:room] + [EOS]
    ids = (p + a)[:BLOCK]
    labs = ([-100] * len(p) + a)[:BLOCK]
    return ids, labs

train_samples = [encode_pair(r) for r in train_rows]
val_samples = [encode_pair(r) for r in val_rows]
print("max len", max(len(x[0]) for x in train_samples), flush=True)

replay_map = np.memmap(REPLAY, dtype=np.uint16, mode="r")
def replay_sample():
    off = random.randrange(0, len(replay_map) - BLOCK - 1)
    ids = np.asarray(replay_map[off:off + BLOCK + 1], dtype=np.int64)
    return ids[:-1].tolist(), ids[1:].tolist()

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total = len(train_samples) + int(len(train_samples) * REPLAY_RATIO / (1 - REPLAY_RATIO))
steps_per_epoch = total // (BATCH * ACCUM)
import math
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * s / max(1, steps_per_epoch))))

def batch_loss(batch):
    m = max(len(x) for x, _ in batch)
    ids = torch.zeros((len(batch), m), dtype=torch.long)
    labs = torch.full((len(batch), m), -100, dtype=torch.long)
    for j, (x, y) in enumerate(batch):
        ids[j, :len(x)] = torch.tensor(x)
        labs[j, :len(y)] = torch.tensor(y)
    ids, labs = ids.to(DEV), labs.to(DEV)
    logits, _ = model(ids)
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labs[:, 1:].reshape(-1), ignore_index=-100)

def eval_loss():
    model.eval(); tot = 0.0; n = 0
    with torch.inference_mode():
        for i in range(0, min(len(val_samples), 400), BATCH):
            b = val_samples[i:i + BATCH]
            if not b: break
            tot += float(batch_loss(b)); n += 1
    model.train()
    return tot / max(1, n)

random.shuffle(train_samples)
t0 = time.time(); step = 0; micro = 0
model.train()
opt.zero_grad(set_to_none=True)
for si, sample in enumerate(train_samples):
    use_replay = random.random() < REPLAY_RATIO
    b = [replay_sample() if use_replay else sample]
    loss = batch_loss(b) / 1
    loss.backward()
    micro += 1
    if micro % ACCUM == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 100 == 0:
            print("step", step, "loss", round(float(loss.detach()), 4), "lr", round(sched.get_last_lr()[0], 8), "%.0fs" % (time.time() - t0), flush=True)
        if step % 1000 == 0:
            print("VAL loss", round(eval_loss(), 4), flush=True)
            torch.save({"model": model.state_dict(), "model_config": model_config, "step": step}, OUT)
print("final val", round(eval_loss(), 4), flush=True)
torch.save({"model": model.state_dict(), "model_config": model_config, "step": step}, OUT)
print("saved", OUT, flush=True)
