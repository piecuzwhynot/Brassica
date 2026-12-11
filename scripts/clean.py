"""Resource-limited corpus cleaner.

Filters: normalisation, length, character mix, repetition, exact-duplicate, PII.
Throttles CPU (affinity + nice), RAM (bounded dedup set, streaming) and disk (sleep per MB).
"""
import argparse, ast, hashlib, io, json, os, re, time

try:
    import psutil
except Exception:
    psutil = None


EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\-\s]{7,}\d)(?!\d)")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
WS = re.compile(r"[ \t]+")


def limit_resources(cores=2, nice=True, mem_mb=None):
    """Keep the machine usable while we chew through GBs."""
    if psutil is None:
        return
    p = psutil.Process()
    try:
        if nice:
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    try:
        p.cpu_affinity(list(range(cores)))
    except Exception:
        pass
    if mem_mb:
        try:
            p.memory_info()
        except Exception:
            pass


def clean_text(s):
    s = s.replace("\r", "")
    s = CTRL.sub("", s)
    s = WS.sub(" ", s)
    return s.strip()


def mask_pii(s):
    s = EMAIL.sub("[email]", s)
    s = PHONE.sub("[phone]", s)
    return s


def bad_ratio(s, ch):
    return s.count(ch) / max(1, len(s))


def passes_text(p, min_len, max_len, alpha_min, digit_max):
    n = len(p)
    if n < min_len or n > max_len:
        return "length"
    letters = sum(c.isalpha() for c in p)
    digits = sum(c.isdigit() for c in p)
    if letters / n < alpha_min:
        return "low_alpha"
    if digits / n > digit_max:
        return "high_digit"
    if bad_ratio(p, "\n") > 0.3:
        return "newlines"
    words = p.split()
    if len(words) > 20:
        uniq = len(set(w.lower() for w in words))
        if uniq / len(words) < 0.25:
            return "repetitive"
    return None


def passes_chat(p, min_asst_words=5):
    if "User:" not in p or "Assistant:" not in p:
        return "no_turns"
    if len(p) < 60:
        return "too_short"
    # every assistant turn must say something substantive
    for line in p.split("\n"):
        if line.startswith("Assistant: "):
            body = line[len("Assistant: "):].strip()
            if len(body.split()) < min_asst_words:
                return "short_reply"
    return None


def passes_code(p):
    if len(p) < 150 or len(p) > 12000:
        return "length"
    try:
        ast.parse(p)
    except Exception:
        return "no_parse"
    return None


def run(args):
    limit_resources(cores=args.cores)
    drop = [x.strip().lower() for x in args.drop_patterns.split(",") if x.strip()]
    seen = set()
    stats = {"kept": 0, "dropped": 0, "dup": 0, "reasons": {}}
    kept_chars = 0
    samples_kept, samples_dropped = [], []
    t0 = time.time()
    mb_since_sleep = 0.0

    with io.open(args.input, "r", encoding="utf-8", errors="ignore") as f, \
         io.open(args.output, "w", encoding="utf-8", newline="\n") as out:
        buf = []
        for line in f:
            if line.strip():
                buf.append(line.rstrip("\n"))
                continue
            if not buf:
                continue
            para = clean_text("\n".join(buf))
            buf = []
            if not para:
                continue

            reason = None
            low = para.lower()
            if drop and any(d in low for d in drop):
                reason = "banned_pattern"
            elif args.mode == "chat":
                reason = passes_chat(para, args.min_asst_words)
            elif args.mode == "code":
                reason = passes_code(para)
            else:
                reason = passes_text(para, args.min_len, args.max_len, args.min_alpha, args.max_digit)

            if reason is None:
                key = hashlib.blake2b(para[:2000].lower().encode("utf-8", "ignore"), digest_size=16).hexdigest()
                if key in seen:
                    reason = "duplicate"
                    stats["dup"] += 1
                else:
                    seen.add(key)
                    if len(seen) > args.max_seen:
                        seen.clear()

            if reason:
                stats["dropped"] += 1
                stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1
                if len(samples_dropped) < 5:
                    samples_dropped.append({"reason": reason, "text": para[:200]})
                continue

            if args.mask_pii:
                para = mask_pii(para)
            out.write(para + "\n\n")
            stats["kept"] += 1
            kept_chars += len(para)
            if len(samples_kept) < 5:
                samples_kept.append(para[:200])

            mb_since_sleep += len(para) / 1e6
            if mb_since_sleep >= args.sleep_every_mb:
                time.sleep(args.sleep_seconds)
                mb_since_sleep = 0.0

    stats["kept_mb"] = round(kept_chars / 1e6, 1)
    stats["minutes"] = round((time.time() - t0) / 60, 1)
    stats["samples_kept"] = samples_kept
    stats["samples_dropped"] = samples_dropped
    with io.open(args.report, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if not k.startswith("samples")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--mode", choices=["text", "chat", "code"], default="text")
    ap.add_argument("--min-len", type=int, default=80)
    ap.add_argument("--max-len", type=int, default=20000)
    ap.add_argument("--min-alpha", type=float, default=0.5)
    ap.add_argument("--max-digit", type=float, default=0.3)
    ap.add_argument("--max-seen", type=int, default=2_000_000)
    ap.add_argument("--mask-pii", action="store_true")
    ap.add_argument("--min-asst-words", type=int, default=5)
    ap.add_argument("--drop-patterns", default="")
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--sleep-every-mb", type=float, default=20.0)
    ap.add_argument("--sleep-seconds", type=float, default=0.05)
    args = ap.parse_args()
    run(args)