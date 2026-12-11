# -*- coding: utf-8 -*-
"""SFT v3: 2k general + persona oversampled, 1 epoch."""
import json, os, random, sys, time
os.environ.setdefault("HF_HOME", r"C:/Users/user/hf_cache")
import torch
import torch.nn.functional as F

HERE = r"C:/Cauliflower-0"
sys.path.insert(0, os.path.join(HERE, "src"))
from model import Cauliflower, ModelConfig
from tokenizer import load_tokenizer

CKPT_IN = r"D:\Cauliflower 1 V3\ckpt_best.pt"
DATA = os.path.join(HERE, "data", "sft_v3.jsonl")
OUT = os.path.join(HERE, "runs_sft", "ckpt_sft3.pt")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NL = chr(10)
LR = 2e-5
EPOCHS = 1
PERSONA_REPEAT = 5

tok = load_tokenizer(os.path.join(HERE, "data", "bpe4096.json"))
ck = torch.load(CKPT_IN, map_location="cpu", weights_only=False)
cfg = ModelConfig(**ck["model_config"])
model = Cauliflower(cfg)
model.load_state_dict(ck["model"])
model.to(DEV)
model_config = ck["model_config"]
del ck
import gc; gc.collect(); torch.cuda.empty_cache()
EOS = tok.eot_id

rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
expanded = []
for r in rows:
    rep = PERSONA_REPEAT if r.get("src") == "persona" else 1
    expanded.extend([r] * rep)
random.seed(0)
random.shuffle(expanded)
print("rows:", len(rows), "expanded:", len(expanded), "device:", DEV, flush=True)

samples = []
for r in expanded:
    u = r["user"].strip(); a = r["assistant"].strip()
    if not u or not a:
        continue
    p_ids = tok.encode("User: " + u + NL + "Assistant: ")
    a_ids = tok.encode(" " + a) + [EOS]
    ids = (p_ids + a_ids)[:320]
    labs = ([-100] * len(p_ids) + a_ids)[:320]
    samples.append((ids, labs))
print("samples:", len(samples), flush=True)

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
step = 0; t0 = time.time()
for ep in range(EPOCHS):
    random.shuffle(samples)
    for ids, labs in samples:
        x = torch.tensor([ids], dtype=torch.long, device=DEV)
        y = torch.tensor([labs], dtype=torch.long, device=DEV)
        logits, _ = model(x)
        lg = logits[:, :-1].reshape(-1, logits.size(-1))
        tg = y[:, 1:].reshape(-1)
        loss = F.cross_entropy(lg, tg, ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 200 == 0:
            print("step %d loss %.4f %.0fs" % (step, float(loss.detach()), time.time() - t0), flush=True)

model.eval()
tests = ["hello", "who are you", "im tired", "whats 1+1", "whats the time", "tell me a joke",
         "I feel like nobody understands me", "are you real"]
for q in tests:
    pr = "User: " + q + NL + "Assistant: "
    ii = torch.tensor([tok.encode(pr)], dtype=torch.long, device=DEV)
    with torch.inference_mode():
        oo = model.generate(ii, max_new_tokens=60, temperature=0.6, top_k=30, repetition_penalty=1.05, eos_token_id=0)
    gen = oo[0].tolist()[len(tok.encode(pr)):]
    print("TEST", q, "->", repr(tok.decode(gen)[:160]), flush=True)

torch.save({"model": model.state_dict(), "model_config": model_config,
            "args": {"sft3": True, "rows": len(samples), "lr": LR}}, OUT)
print("saved", OUT, flush=True)
