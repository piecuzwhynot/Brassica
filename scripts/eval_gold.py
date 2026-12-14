# -*- coding: utf-8 -*-
"""Gold-set evaluation: generate, then judge against the reference answer."""
import argparse, json, os, sys, time, urllib.request
os.environ.setdefault("HF_HOME", r"C:/Users/user/hf_cache")
import torch

HERE = r"C:/Cauliflower-0"
sys.path.insert(0, os.path.join(HERE, "src"))
from model import Cauliflower, ModelConfig
from tokenizer import load_tokenizer

DEV = "cuda"
NL = chr(10)
GOLD = os.path.join(HERE, "data", "gold_set_200.jsonl")

JUDGE = """You compare a model answer with a reference answer.

Score:
1.0 = the model answer means the same thing and is on-topic
0.5 = related, or partly right, or acceptable but vague
0.0 = wrong, unrelated, contradicts the user, or misses the point

Examples:
User: what is 2+2
Reference: 4
Answer: 4
Score: 1.0

User: what is 2+2
Reference: 4
Answer: A dog waited by the gate.
Score: 0.0

User: who are you
Reference: I am Cauliflower, a small model trained from scratch.
Answer: Cauliflower here, nice to meet you.
Score: 0.5

Now rate this one. Reply JSON only: {"score": <number>, "reason": "<15 words>"}

User: {q}
Reference: {r}
Answer: {a}"""

def judge(q, ref, ans):
    prompt = JUDGE.replace("{q}", q).replace("{r}", ref).replace("{a}", ans)
    body = json.dumps({"model": "qwen2.5:1.5b-instruct", "stream": False,
                       "messages": [{"role": "user", "content": prompt}],
                       "options": {"temperature": 0.0}}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        txt = json.loads(r.read().decode())["message"]["content"]
    i, j = txt.find("{"), txt.rfind("}")
    obj = json.loads(txt[i:j+1])
    return float(obj.get("score", 0)), str(obj.get("reason", ""))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()
    gold = [json.loads(l) for l in open(GOLD, encoding="utf-8") if l.strip()][:args.limit]
    tok = load_tokenizer(os.path.join(HERE, "data", "bpe4096.json"))
    ck = torch.load(args.ckpt, map_location=DEV, weights_only=False)
    model = Cauliflower(ModelConfig(**ck["model_config"])).to(DEV)
    model.load_state_dict(ck["model"]); model.eval()
    out = []
    for i, g in enumerate(gold):
        ids = tok.encode("User: " + g["user"] + NL + "Assistant:")
        ii = torch.tensor([ids], dtype=torch.long, device=DEV)
        with torch.inference_mode():
            oo = model.generate(ii, max_new_tokens=60, temperature=0.6, top_k=30,
                                repetition_penalty=1.05, eos_token_id=0)
        ans = tok.decode(oo[0].tolist()[len(ids):]).strip()
        sc, reason = None, ""
        for attempt in range(3):
            try:
                sc, reason = judge(g["user"], g["reference"], ans)
                break
            except Exception as e:
                reason = "judge error: " + str(e)[:60]
                time.sleep(2)
        if sc is None:
            sc = 0.0
        out.append({"id": g["id"], "category": g["category"], "user": g["user"], "reference": g["reference"],
                    "answer": ans, "score": sc, "reason": reason})
        if i % 20 == 0:
            print(args.tag, i, round(sc, 1), flush=True)
    cats = {}
    for x in out:
        cats.setdefault(x["category"], []).append(x["score"])
    summary = {"overall": round(sum(x["score"] for x in out) / len(out), 4),
               "bad_rate": round(100 * sum(1 for x in out if x["score"] < 0.5) / len(out), 1),
               "by_category": {k: {"mean": round(sum(v) / len(v), 3), "n": len(v),
                                   "bad": round(100 * sum(1 for s in v if s < 0.5) / len(v), 1)}
                               for k, v in cats.items()}}
    print(json.dumps(summary, indent=2), flush=True)
    with open(os.path.join(HERE, "docs", "GOLD_%s.json" % args.tag), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "items": out}, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
