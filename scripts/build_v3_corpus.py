# -*- coding: utf-8 -*-
"""Build V3 corpus: cleaned dialogue + C4 + own behaviour data + stories, with EOS."""
import io, os

CHAT = r"D:\Cauliflower-0-data\chat"
C4 = r"D:\Cauliflower-0\data\raw\c4_clean.txt"
STORY = r"D:\Cauliflower-0\data\tinystories_train_180mb.txt"
SMALL = r"D:\Cauliflower-0\data"
OUTDIR = r"D:\Cauliflower-0-data\next"
OUT = os.path.join(OUTDIR, "train_v3.txt")
EOS = "<|endoftext|>"
os.makedirs(OUTDIR, exist_ok=True)

TOTAL = 3_300_000_000
T = {"dialogue": int(TOTAL*0.60), "c4": int(TOTAL*0.34), "small": int(TOTAL*0.03), "story": int(TOTAL*0.03)}

def copy_chat(src, out, want, state):
    while state["written"] < want:
        with io.open(src, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("Assistant: "):
                    line += EOS
                data = (line + "\n").encode("utf-8")
                out.write(data)
                state["written"] += len(data)
                if state["written"] >= want:
                    return

def copy_docs(src, out, want, state):
    while state["written"] < want:
        buf = []
        with io.open(src, encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.strip():
                    buf.append(line.rstrip("\n"))
                    continue
                if not buf:
                    continue
                doc = "\n".join(buf) + EOS
                buf = []
                data = (doc + "\n\n").encode("utf-8")
                out.write(data)
                state["written"] += len(data)
                if state["written"] >= want:
                    return

parts = []
with open(OUT, "wb") as out:
    chat_sources = ["wildchat_v3.txt", "ultrachat1_v3.txt", "ultrachat2_v3.txt"]
    per = T["dialogue"] // len(chat_sources)
    for name in chat_sources:
        p = os.path.join(CHAT, name)
        s = {"written": 0}
        copy_chat(p, out, per, s)
        parts.append((name.replace(".txt", ""), s["written"]))

    per_small = T["small"] // 4
    for name in ["identity_qa.txt", "uncertain_qa2.txt", "empathy_qa.txt", "clarify_qa.txt"]:
        p = os.path.join(SMALL, name)
        s = {"written": 0}
        copy_chat(p, out, per_small, s)
        parts.append((name.replace(".txt", ""), s["written"]))

    s = {"written": 0}
    copy_docs(C4, out, T["c4"], s)
    parts.append(("c4", s["written"]))

    s = {"written": 0}
    copy_docs(STORY, out, T["story"], s)
    parts.append(("story", s["written"]))

total = os.path.getsize(OUT)
print("total GB:", round(total/1e9, 2), "| est tokens:", round(total/2.75/1e6), "M")
for k, v in sorted(parts, key=lambda x: -x[1]):
    print("  %-16s %7.1f MB %5.1f%%" % (k, v/1e6, 100.0*v/total))
