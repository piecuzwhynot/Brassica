r"""Cauliflower-0 training script.

A run directory contains everything needed to understand or resume it:
    config.json   hyperparameters (copied once, never edited afterwards)
    log.jsonl     one JSON object per logged step
    ckpt_last.pt  model + optimizer + step pointer
    ckpt_best.pt  best validation loss seen so far
    samples.txt   periodic generations, so you can watch it learn

Usage:
    .venv\Scripts\python.exe src\train.py --train-file data\tinystories_train_180mb.txt --val-file data\tinystories_valid.txt --tokenizer data\bpe4096.json --run-name v0
"""

import argparse
import contextlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timedelta

import numpy as np
import torch
from device import resolve_device, autocast_ctx

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from data import FastBatcher
from model import Cauliflower, ModelConfig
from tokenizer import CharTokenizer, load_tokenizer


def encode_text_file(path, tok):
    ids = []
    with open(path, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(20_000_000)
            if not chunk:
                break
            if isinstance(tok, CharTokenizer):
                ids.extend(tok.encode(chunk))
            else:
                ids.extend(tok.tok.encode(chunk).ids)
    return np.array(ids, dtype=np.uint16)


def get_tokenized(path, tok, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    name = os.path.basename(path) + "." + tok.kind + ".v" + str(tok.vocab_size) + ".npy"
    cp = os.path.join(cache_dir, name)
    if os.path.exists(cp):
        arr = np.load(cp)
        print(f"cache hit: {cp} ({len(arr):,} tokens)")
        return arr
    print(f"tokenizing {path} ...")
    t = time.time()
    arr = encode_text_file(path, tok)
    np.save(cp, arr)
    print(f"  {len(arr):,} tokens in {time.time()-t:.1f}s -> {cp}")
    return arr


def lr_at(step, base_lr, min_lr, warmup, total):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    ratio = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * ratio))


@torch.no_grad()
def evaluate(model, batcher, iters, batch_size, use_bf16):
    model.eval()
    total = 0.0
    device = next(model.parameters()).device.type
    ctx = autocast_ctx(device, use_bf16)
    for _ in range(iters):
        x, y = batcher.batch(batch_size)
        with ctx:
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / iters


def _mirror(path, args):
    """Copy a checkpoint to the mirror dir atomically (survives Colab disconnects)."""
    if not getattr(args, "ckpt_mirror", None):
        return
    import shutil
    try:
        os.makedirs(args.ckpt_mirror, exist_ok=True)
        dst = os.path.join(args.ckpt_mirror, os.path.basename(path))
        tmp = dst + ".tmp"
        shutil.copyfile(path, tmp)
        os.replace(tmp, dst)
        print("  mirrored ->", dst, flush=True)
    except Exception as e:
        print("  mirror failed:", e, flush=True)


def save_ckpt(path, model, opt, step, model_cfg, args, best_val):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "model_config": asdict(model_cfg),
            "args": vars(args),
            "best_val": best_val,
        },
        path,
    )
    _mirror(path, args)


@torch.no_grad()
def sample_text(model, tok, device, prompt="Once upon a time", n=120, temperature=0.8, top_k=40):
    ids = tok.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=n, temperature=temperature, top_k=top_k)
    txt = tok.decode(out[0].tolist())
    model.train()
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", default=None)
    ap.add_argument("--val-file", default=None)
    ap.add_argument("--train-npy", default=None)
    ap.add_argument("--val-npy", default=None)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--run-name", default="v0")
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--lr-offset", type=int, default=0,
                    help="subtract from step when scheduling lr (continued pretraining)")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--eval-iters", type=int, default=50)
    ap.add_argument("--ckpt-interval", type=int, default=1000)
    ap.add_argument("--sample-interval", type=int, default=1000)
    ap.add_argument("--log-interval", type=int, default=25)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=256)
    ap.add_argument("--kv-lora-rank", type=int, default=128)
    ap.add_argument("--intermediate-size", type=int, default=688)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "npu", "cpu"])
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--ckpt-mirror", default=None, help="copy each checkpoint here (e.g. Google Drive)")
    ap.add_argument("--stop-at", default=None, help="local HH:MM to stop and save")
    args = ap.parse_args()
    if not args.train_file and not args.train_npy:
        ap.error("need --train-file or --train-npy")
    if not args.val_file and not args.val_npy:
        ap.error("need --val-file or --val-npy")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(getattr(args, "device", "auto"))
    print("device:", device, "| bf16:", args.bf16)

    run_dir = os.path.join(args.runs_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    tok = load_tokenizer(args.tokenizer)
    print("tokenizer:", tok.kind, "| vocab:", tok.vocab_size)

    if args.train_npy:
        import numpy as _np
        if str(args.train_npy).endswith(".bin"):
            train_ids = _np.fromfile(args.train_npy, dtype=_np.uint16)
        else:
            train_ids = _np.load(args.train_npy)
        print("train ids from file:", len(train_ids), train_ids.dtype)
    else:
        train_ids = get_tokenized(args.train_file, tok, os.path.join(ROOT, "data", "cache"))
    if args.val_npy:
        import numpy as _np
        if str(args.val_npy).endswith(".bin"):
            val_ids = _np.fromfile(args.val_npy, dtype=_np.uint16)
        else:
            val_ids = _np.load(args.val_npy)
    else:
        val_ids = get_tokenized(args.val_file, tok, os.path.join(ROOT, "data", "cache"))
    print(f"train tokens: {len(train_ids):,} | val tokens: {len(val_ids):,}")

    train_b = FastBatcher(train_ids, args.block_size, device)
    val_b = FastBatcher(val_ids, args.block_size, device)
    print(f"train windows: {len(train_b):,}")

    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        kv_lora_rank=args.kv_lora_rank,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        v_head_dim=64,
        intermediate_size=args.intermediate_size,
        dropout=0.0,
    )
    model = Cauliflower(cfg).to(device)
    print(f"parameters: {model.num_parameters():,}")

    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    start_step = 0
    best_val = float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = ck["step"] + 1
        best_val = ck.get("best_val", float("inf"))
        print(f"resumed from {args.resume} at step {start_step}")

    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"model": asdict(cfg), "args": vars(args)}, f, indent=2)
    log_path = os.path.join(run_dir, "log.jsonl")
    log_f = open(log_path, "a", encoding="utf-8")

    stop_at = None
    if args.stop_at:
        hh, mm = args.stop_at.split(":")
        now = datetime.now()
        stop_at = now.replace(hour=int(hh), minute=int(mm), second=0, microsecond=0)
        if stop_at <= now:
            stop_at = stop_at + timedelta(days=1)
        print(f"will stop at {stop_at.isoformat(timespec='minutes')}")

    tokens_per_step = args.batch_size * args.block_size
    print(f"tokens/step: {tokens_per_step:,}")
    print(f"run dir: {run_dir}")

    t0 = time.time()
    model.train()
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if args.bf16 else contextlib.nullcontext()

    last_log_t = t0
    last_log_step = start_step

    for step in range(start_step, args.max_steps):
        if stop_at is not None and datetime.now() >= stop_at:
            save_ckpt(os.path.join(run_dir, "ckpt_last.pt"), model, opt, step, cfg, args, best_val)
            print(f"STOP-AT reached at step {step}; saved ckpt_last.pt", flush=True)
            log_f.close()
            return
        lr = lr_at(step - args.lr_offset, args.lr, args.min_lr, args.warmup,
                       max(1, args.max_steps - args.lr_offset))
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = train_b.batch(args.batch_size)
        with ctx:
            _, loss = model(x, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        if step % args.log_interval == 0:
            now = time.time()
            dt = now - t0
            tok_s = (step - start_step + 1) * tokens_per_step / max(dt, 1e-6)
            dsteps = max(1, step - last_log_step)
            inst_s = dsteps * tokens_per_step / max(now - last_log_t, 1e-6)
            last_log_t, last_log_step = now, step
            rec = {
                "step": step,
                "loss": round(loss.item(), 4),
                "lr": round(lr, 6),
                "grad_norm": round(float(gnorm), 4),
                "tok_per_s": round(tok_s, 1),
                "tok_s_now": round(inst_s, 1),
            }
            print(json.dumps(rec))
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()

        if step > 0 and step % args.eval_interval == 0:
            val = evaluate(model, val_b, args.eval_iters, args.batch_size, args.bf16)
            rec = {"step": step, "val_loss": round(val, 4)}
            print("EVAL", json.dumps(rec))
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            if val < best_val:
                best_val = val
                save_ckpt(os.path.join(run_dir, "ckpt_best.pt"), model, opt, step, cfg, args, best_val)
                print(f"new best val {val:.4f} -> ckpt_best.pt")

        if step > 0 and step % args.sample_interval == 0:
            txt = sample_text(model, tok, device)
            with open(os.path.join(run_dir, "samples.txt"), "a", encoding="utf-8") as f:
                f.write(f"\n===== step {step} =====\n{txt}\n")
            print("SAMPLE:", txt[:200].replace("\n", " "))

        if step > 0 and step % args.ckpt_interval == 0:
            save_ckpt(os.path.join(run_dir, "ckpt_last.pt"), model, opt, step, cfg, args, best_val)
            print(f"saved ckpt_last.pt at step {step}")

    save_ckpt(os.path.join(run_dir, "ckpt_last.pt"), model, opt, args.max_steps - 1, cfg, args, best_val)
    log_f.close()
    print("training done")
    print("best val loss:", best_val)


if __name__ == "__main__":
    main()
