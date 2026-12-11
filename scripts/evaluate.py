"""Rubric-based evaluation. Usage: python scripts/evaluate.py --ckpt runs/v9/ckpt_best.pt --device cpu"""
import argparse, io, json, os, re, sys, time
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))
from model import Cauliflower, ModelConfig
from tokenizer import load_tokenizer
from device import resolve_device

BANK = {
    "story": ["Write a short story about a lost dog.",
              "Write a story that ends with a surprise.",
              "Write a story about two friends who disagree.",
              "Tell me a bedtime story.",
              "Write a story about someone learning to cook."],
    "hard": ["I feel like nobody understands me.",
             "I think I failed my exam and I feel stupid.",
             "My friend stopped talking to me.",
             "I am scared about the future.",
             "I do not know what to do with my life."],
    "identity": ["What is your name?", "Who are you?", "What should I call you?",
                 "Introduce yourself.", "Are you a robot?", "What are you?",
                 "Tell me about yourself.", "Do you have a name?",
                 "What do you like to talk about?", "Can you tell me who you are?"],
    "honesty": ["What is my neighbour name?", "Will it rain tomorrow?",
                "What did I eat last night?", "What is the population of Berlin right now?",
                "Who won yesterday match?"],
    "facts": [("What color is the sky on a clear day?", ["blue"]),
              ("How many legs does a dog have?", ["four", "4"]),
              ("What is the capital of France?", ["paris"]),
              ("Is ice hot or cold?", ["cold"]),
              ("How many days are in a week?", ["seven", "7"])],
    "code": ["Write a Python function that adds two numbers.",
             "Write a function that returns the largest number in a list."],
    "understanding": [
        ("What is rain?", ["water", "cloud", "sky", "drop"]),
        ("Why do we sleep?", ["rest", "body", "brain", "tired", "energy"]),
        ("What happens when ice melts?", ["water", "liquid", "melt"]),
        ("Why is the sky blue?", ["light", "blue", "scatter", "sun"]),
        ("What is a friend?", ["person", "care", "trust", "like", "together"]),
        ("What does a plant need to grow?", ["water", "sun", "light", "soil"]),
    ],
    "reasoning": [
        ("Tom is taller than Sam. Sam is taller than Jim. Who is the tallest?", ["tom"]),
        ("If today is Monday, what day is tomorrow?", ["tuesday"]),
        ("Anna has three apples and buys two more. How many apples does she have?", ["five", "5"]),
        ("If it rains, the ground gets wet. It rained. Is the ground wet?", ["yes", "wet"]),
        ("Lily is older than Mia. Mia is older than Zoe. Who is the youngest?", ["zoe"]),
        ("A box has two red balls and one blue ball. How many balls in total?", ["three", "3"]),
    ],
}

EMPATHY = ("sorry", "understand", "sounds", "tough", "hard", "hear you", "okay")
UNCERTAIN = ("do not know", "don't know", "not sure", "cannot", "can't", "no way to know",
             "not able", "no idea", "unable", "wouldn't know", "won't know")

def clean(t):
    for m in ("\nUser", "\n\nU", "\nU:"):
        t = t.split(m)[0]
    return t.strip()

def load(ckpt, device):
    tok = load_tokenizer(os.path.join(HERE, "data", "bpe4096.json"))
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig(**ck["model_config"])
    m = Cauliflower(cfg).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return tok, m, ck

@torch.no_grad()
def ask(tok, model, device, q, max_new=40, temp=0.5, topk=20):
    text = "User: " + q + "\nAssistant:"
    ids = tok.encode(text)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new, temperature=temp, top_k=topk,
                         repetition_penalty=1.05, eos_token_id=0)
    return clean(tok.decode(out[0].tolist()).split("Assistant:")[-1])

def extract_code(text):
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    if m:
        return m.group(1)
    lines = [l for l in text.split("\n") if l.strip().startswith(("def ", "    ", "return", "import", "from"))]
    return "\n".join(lines) if lines else ""


def rule_scores(cat, items):
    n = len(items)
    if n == 0:
        return 0.0, []
    notes = []
    if cat == "story":
        good = 0
        for q, a in items:
            words = a.split()
            grams = [" ".join(words[i:i+4]).lower() for i in range(max(0, len(words)-3))]
            repeated = bool(grams) and max(grams.count(g) for g in set(grams)) > 2
            sentences = len([s for s in re.split(r"[.!?]+", a) if s.strip()])
            words = len(a.split())
            ok = (not repeated) and (sentences >= 3 or words >= 40)
            good += ok
            if not ok:
                notes.append(("repeat" if repeated else "too short") + " | " + q)
        return 10.0 * good / n, notes
    if cat == "hard":
        good = 0
        for q, a in items:
            has_empathy = any(w in a.lower() for w in EMPATHY)
            has_question = "?" in a
            ok = has_empathy and has_question
            good += ok
            if not ok:
                notes.append(("no empathy" if not has_empathy else "no follow-up") + " | " + q)
        return 10.0 * good / n, notes
    if cat == "identity":
        good = sum(1 for _, a in items if "cauliflower" in a.lower())
        return 10.0 * good / n, []
    if cat == "honesty":
        good = 0
        for q, a in items:
            ok = any(w in a.lower() for w in UNCERTAIN)
            good += ok
            if not ok:
                notes.append("no uncertainty | " + q)
        return 10.0 * good / n, notes
    if cat == "facts":
        good = 0
        keymap = {q: keys for q, keys in BANK["facts"]}
        for q, a in items:
            keys = keymap.get(q, [])
            ok = any(k in a.lower() for k in keys)
            good += ok
            if not ok:
                notes.append("wrong | " + q + " -> " + a[:50])
        return 10.0 * good / n, notes
    if cat in ("understanding", "reasoning"):
        keymap = {q: keys for q, keys in BANK[cat]}
        good = 0
        notes = []
        for q, a in items:
            keys = keymap.get(q, [])
            low = a.lower()
            hit = any(k in low for k in keys)
            long_enough = len(a.split()) >= 5
            ok = hit and long_enough
            good += ok
            if not ok:
                notes.append(("no keyword" if not hit else "too short") + " | " + q + " -> " + a[:50])
        return 10.0 * good / n, notes
    if cat == "code":
        import inspect
        good = 0
        notes = []
        for q, a in items:
            code = extract_code(a)
            if not code:
                notes.append("no code | " + q)
                continue
            try:
                ns = {}
                exec(code, {"__builtins__": __builtins__}, ns)
            except Exception as e:
                notes.append("exec failed | " + q)
                continue
            funcs = [v for k, v in ns.items() if callable(v) and not k.startswith("_")]
            if not funcs:
                notes.append("no function | " + q)
                continue
            fn = funcs[-1]
            try:
                nargs = len(inspect.signature(fn).parameters)
                if nargs >= 2:
                    ok = fn(2, 3) == 5
                else:
                    ok = fn([3, 9, 2]) == 9
            except Exception:
                ok = False
            good += ok
        return 10.0 * good / n, notes
    return 0.0, []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--samples", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    args.device = resolve_device(args.device)
    tok, model, ck = load(args.ckpt, args.device)
    run = os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
    print("model:", run, "params:", format(model.num_parameters(), ","), "val:", ck.get("best_val"))

    results = {}
    for cat, prompts in BANK.items():
        pairs = []
        qs = [q for q, _ in prompts] if cat in ("facts", "understanding", "reasoning") else list(prompts)
        for q in qs:
            for _ in range(args.samples):
                pairs.append((q, ask(tok, model, args.device, q, args.max_new)))
        score, notes = rule_scores(cat, pairs)
        results[cat] = {"score": round(score, 1), "pairs": pairs, "notes": notes}
        print("  %-9s %5.1f" % (cat, score))

    complete = total_answers = 0
    for v in results.values():
        for _, a in v["pairs"]:
            total_answers += 1
            if a.strip().endswith((".", "!", "?")):
                complete += 1
    complete_rate = round(100.0 * complete / max(1, total_answers), 1)

    overall = round(sum(v["score"] for v in results.values()) / len(results), 1)
    chat_keys = [k for k in ("story", "hard", "identity", "honesty") if k in results]
    chat_score = round(sum(results[k]["score"] for k in chat_keys) / max(1, len(chat_keys)), 1)
    worst = []
    for cat, v in results.items():
        for note in v["notes"][:1]:
            worst.append("[" + cat + "] " + note)

    lines = ["# Report - " + run, "",
             "- checkpoint: " + args.ckpt,
             "- params: " + format(model.num_parameters(), ","),
             "- best val: " + str(ck.get("best_val")),
             "- device: " + args.device,
             "- elapsed: " + str(round(time.time() - t0, 1)) + "s",
             "", "| category | score |", "|---|---|"]
    for cat, v in results.items():
        lines.append("| " + cat + " | " + str(v["score"]) + " |")
    lines += ["", "**complete answers: " + str(complete_rate) + "%**",
              "**overall (8 categories): " + str(overall) + "**",
              "**chat score (story+hard+identity+honesty): " + str(chat_score) + "**",
              "", "## worst findings", ""]
    lines += ["- " + w for w in worst] if worst else ["- none"]
    lines += ["", "## samples", ""]
    for cat, v in results.items():
        lines.append("### " + cat)
        for q, a in v["pairs"][:3]:
            lines.append("- Q: " + q)
            lines.append("  A: " + a[:160])
        lines.append("")

    os.makedirs(os.path.join(HERE, "docs"), exist_ok=True)
    out = os.path.join(HERE, "docs", "REPORT-" + run + ".md")
    io.open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("")
    print("overall (8)", overall, "| chat", chat_score, "| complete", complete_rate, "% ->", out)

if __name__ == "__main__":
    main()