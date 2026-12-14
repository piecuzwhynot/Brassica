# -*- coding: utf-8 -*-
"""Benchmark Cauliflower on standard small-model tasks (datasets-based, fixed scoring)."""
import argparse, json, math, os, sys, time
os.environ.setdefault("HF_HOME", r"C:/Users/user/hf_cache")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from model import Cauliflower, ModelConfig
from tokenizer import load_tokenizer

def logprob(model, tok, context, continuation, device, block):
    cont = tok.encode(continuation)
    if not cont:
        return -1e9
    ctx = tok.encode(context)
    keep = max(1, block - len(cont) - 1)
    ctx = ctx[-keep:] if keep > 0 else []
    if len(ctx) == 0:
        if len(cont) < 2:
            return -1e9
        ids = torch.tensor([cont], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits, _ = model(ids)
        logits = logits[0, 0 : len(cont) - 1, :]
        tgt = cont[1:]
    else:
        ids = torch.tensor([ctx + cont], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits, _ = model(ids)
        logits = logits[0, len(ctx) - 1 : len(ctx) - 1 + len(cont), :]
        tgt = cont
    logp = torch.log_softmax(logits.float(), dim=-1)
    idx = torch.tensor(tgt, device=device)
    return float(logp.gather(1, idx[:, None]).sum())

def pick(model, tok, context, options, device, block):
    sc = []
    for o in options:
        lp = logprob(model, tok, context, o, device, block)
        n = max(1, len(tok.encode(o)))
        sc.append(lp / n)
    return int(np.argmax(sc))

def run_mc(ds, build, model, tok, device, block, limit):
    n = min(limit, len(ds)) if limit else len(ds)
    ok = 0
    for i in range(n):
        ctx, opts, label = build(ds[i])
        ok += int(pick(model, tok, ctx, opts, device, block) == label)
    return ok, n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=r"C:/Cauliflower-0/data/bpe4096.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--tasks", default="lambada,hellaswag,arc,winogrande,openbookqa,sciq,boolq,blimp,wikitext")
    ap.add_argument("--out", default=r"C:/Cauliflower-0/docs/BENCH4.json")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    from datasets import load_dataset

    tok = load_tokenizer(args.tokenizer)
    ck = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    cfg = ModelConfig(**ck["model_config"])
    model = Cauliflower(cfg).to(args.device); model.load_state_dict(ck["model"]); model.eval()
    block = cfg.block_size
    print("params:", sum(p.numel() for p in model.parameters()), "block:", block, flush=True)

    R = {}
    t0 = time.time()
    for name in args.tasks.split(","):
        s = time.time()
        try:
            if name == "lambada":
                ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
                n = min(args.limit, len(ds)) if args.limit else len(ds)
                ok = 0
                for i in range(n):
                    txt = ds[i]["text"]; parts = txt.rsplit(" ", 1)
                    if len(parts) != 2:
                        continue
                    ctx, target = parts; cont = tok.encode(target)
                    if not cont:
                        continue
                    keep = max(1, block - len(cont))
                    cids = tok.encode(ctx)[-keep:]
                    ids = torch.tensor([cids + cont], dtype=torch.long, device=args.device)
                    with torch.inference_mode():
                        logits, _ = model(ids)
                    ok += int(int(logits[0, len(cids) - 1].argmax()) == cont[0])
                R["lambada"] = {"acc": round(100 * ok / max(1, n), 2), "n": n}
            elif name == "hellaswag":
                ds = load_dataset("Rowan/hellaswag", split="validation")
                build = lambda r: ((r["ctx"] + " " + (r.get("ctx_b") or "")).strip(), [e.strip() for e in r["endings"]], int(r["label"]))
                ok, n = run_mc(ds, build, model, tok, args.device, block, args.limit)
                R["hellaswag"] = {"acc": round(100 * ok / n, 2), "n": n}
            elif name == "piqa":
                ds = load_dataset("ybisk/piqa", split="validation")
                build = lambda r: (r["goal"], [r["sol1"], r["sol2"]], int(r["label"]))
                ok, n = run_mc(ds, build, model, tok, args.device, block, args.limit)
                R["piqa"] = {"acc": round(100 * ok / n, 2), "n": n}
            elif name == "arc":
                ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation")
                def build(r):
                    ch = r["choices"]
                    return r["question"], ch["text"], ch["label"].index(r["answerKey"])
                ok, n = run_mc(ds, build, model, tok, args.device, block, args.limit)
                R["arc_easy"] = {"acc": round(100 * ok / n, 2), "n": n}
            elif name == "winogrande":
                ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
                n = min(args.limit, len(ds)) if args.limit else len(ds)
                ok = 0
                for i in range(n):
                    r = ds[i]
                    s1 = r["sentence"].replace("_", r["option1"], 1)
                    s2 = r["sentence"].replace("_", r["option2"], 1)
                    l1 = logprob(model, tok, "", s1, args.device, block) / max(1, len(tok.encode(s1)))
                    l2 = logprob(model, tok, "", s2, args.device, block) / max(1, len(tok.encode(s2)))
                    pred = 0 if l1 > l2 else 1
                    ok += int(pred == int(r["answer"]) - 1)
                R["winogrande"] = {"acc": round(100 * ok / max(1, n), 2), "n": n}
            elif name == "openbookqa":
                ds = load_dataset("allenai/openbookqa", "main", split="validation")
                def build(r):
                    ch = r["choices"]
                    return r["question_stem"], ch["text"], ch["label"].index(r["answerKey"])
                ok, n = run_mc(ds, build, model, tok, args.device, block, args.limit)
                R["openbookqa"] = {"acc": round(100 * ok / n, 2), "n": n}
            elif name == "sciq":
                ds = load_dataset("allenai/sciq", split="validation")
                build = lambda r: (r["question"], [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]], 0)
                ok, n = run_mc(ds, build, model, tok, args.device, block, args.limit)
                R["sciq"] = {"acc": round(100 * ok / n, 2), "n": n}
            elif name == "boolq":
                ds = load_dataset("google/boolq", split="validation")
                build = lambda r: (r["passage"] + "\n" + r["question"], ["yes", "no"], 0 if r["answer"] else 1)
                ok, n = run_mc(ds, build, model, tok, args.device, block, args.limit)
                R["boolq"] = {"acc": round(100 * ok / n, 2), "n": n}
            elif name == "blimp":
                from datasets import get_dataset_config_names
                cfgs = get_dataset_config_names("nyu-mll/blimp")
                per = max(1, args.limit // max(1, len(cfgs))) if args.limit else None
                ok = tot = 0
                for c in cfgs:
                    d = load_dataset("nyu-mll/blimp", c, split="train")
                    m = min(per, len(d)) if per else len(d)
                    for i in range(m):
                        r = d[i]
                        g = logprob(model, tok, "", r["sentence_good"], args.device, block)
                        b = logprob(model, tok, "", r["sentence_bad"], args.device, block)
                        ok += int(g > b); tot += 1
                R["blimp"] = {"acc": round(100 * ok / max(1, tot), 2), "n": tot}
            elif name == "wikitext":
                ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
                text = "\n".join([x for x in ds["text"] if x])
                ids = tok.encode(text)
                if args.limit:
                    ids = ids[: args.limit * block]
                stride = block // 2
                nll, ntok = 0.0, 0
                for st in range(0, max(1, len(ids) - block - 1), stride):
                    ch = ids[st: st + block + 1]
                    if len(ch) < 8:
                        break
                    x = torch.tensor([ch[:-1]], dtype=torch.long, device=args.device)
                    y = torch.tensor([ch[1:]], dtype=torch.long, device=args.device)
                    with torch.inference_mode():
                        logits, _ = model(x)
                    nll += float(torch.nn.functional.cross_entropy(logits[0].float(), y[0], reduction="sum"))
                    ntok += len(ch) - 1
                R["wikitext103_ppl"] = {"ppl": round(math.exp(nll / max(1, ntok)), 2), "tokens": ntok}
            key = {"arc": "arc_easy", "wikitext": "wikitext103_ppl"}.get(name, name)
            print("%-12s %s  (%.1fs)" % (name, R.get(key), time.time() - s), flush=True)
        except Exception as e:
            R[name] = {"error": str(e)[:180]}
            print("%-12s ERROR %s" % (name, str(e)[:140]), flush=True)

    R["_meta"] = {"ckpt": args.ckpt, "limit": args.limit, "block": block, "minutes": round((time.time() - t0) / 60, 1)}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2)
    print("saved", args.out, flush=True)

if __name__ == "__main__":
    main()
