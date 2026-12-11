# -*- coding: utf-8 -*-
"""Cauliflower V3 local chat UI."""
import datetime, json, os, re, sys, time
os.environ.setdefault("HF_HOME", r"C:/Users/user/hf_cache")
import torch
from flask import Flask, Response, jsonify, request

HERE = r"C:/Cauliflower-0"
sys.path.insert(0, os.path.join(HERE, "src"))
from model import Cauliflower, ModelConfig
from tokenizer import load_tokenizer

CKPT = os.environ.get("CAULIFLOWER_CKPT", r"C:\Cauliflower-0\runs_sft\ckpt_sft3.pt")
TOK = os.path.join(HERE, "data", "bpe4096.json")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW = 120
BLOCK = 512
NL = chr(10)

LOG = os.path.join(HERE, "logs", "chat.jsonl")
os.makedirs(os.path.dirname(LOG), exist_ok=True)

BAD_ID = re.compile(r"openai|chatgpt|as an ai|created by openai|developed by openai", re.I)
CLICHE = re.compile(r"how (can|may) i (assist|help)|what can i (help|do)|anything else i can|happy to help|glad to help|feel free to|let me know if", re.I)

FALLBACKS = [
    "I'm Cauliflower. Small model, trained from scratch. Still learning.",
    "Not sure what to say to that yet, honestly.",
    "I don't have a good answer for that one.",
]

FEWSHOT = ""

tok = load_tokenizer(TOK)
ck = torch.load(CKPT, map_location=DEV, weights_only=False)
cfg = ModelConfig(**ck["model_config"])
model = Cauliflower(cfg).to(DEV)
model.load_state_dict(ck["model"])
model.eval()
print("loaded", CKPT, "params", sum(p.numel() for p in model.parameters()), "device", DEV, flush=True)

app = Flask(__name__)

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Brassica · Cauliflower V3</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--me:#1f6feb;--bot:#262b36;--txt:#e6e6e6}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;display:flex;flex-direction:column;height:100vh}
header{padding:12px 16px;background:var(--panel);border-bottom:1px solid #2a2f3a;display:flex;justify-content:space-between;align-items:center}
header h1{font-size:16px;margin:0;font-weight:600}header span{font-size:12px;color:#8b93a1}
#chat{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:10px}
.msg{max-width:78%;padding:10px 13px;border-radius:14px;white-space:pre-wrap;word-wrap:break-word}
.me{align-self:flex-end;background:var(--me);border-bottom-right-radius:4px}
.bot{align-self:flex-start;background:var(--bot);border-bottom-left-radius:4px}
#bar{display:flex;gap:8px;padding:12px;background:var(--panel);border-top:1px solid #2a2f3a}
#inp{flex:1;resize:none;height:46px;padding:12px;border-radius:10px;border:1px solid #2a2f3a;background:#0f1115;color:var(--txt);font:inherit}
button{padding:0 18px;border:0;border-radius:10px;background:var(--me);color:#fff;font:inherit;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
.hint{padding:0 16px 8px;color:#6f7787;font-size:12px;display:flex;gap:10px;align-items:center}
</style></head><body>
<header><h1>Brassica · Cauliflower V3</h1><span id="stat">236M · 512 ctx · local GPU</span></header>
<div id="chat"></div>
<div class="hint"><span>Temperature <b id="tv">0.6</b></span>
<input id="temp" type="range" min="0.2" max="1.2" step="0.1" value="0.6" style="width:180px">
<span>low = steady, high = creative</span></div>
<div id="bar"><textarea id="inp" placeholder="Say something…"></textarea><button id="send">Send</button></div>
<script>
const chat=document.getElementById('chat'),inp=document.getElementById('inp'),send=document.getElementById('send');
let history=[];
function add(text,cls){const d=document.createElement('div');d.className='msg '+cls;d.textContent=text;chat.appendChild(d);chat.scrollTop=chat.scrollHeight;return d}
async function go(){
  const t=inp.value.trim(); if(!t||send.disabled) return;
  inp.value=''; add(t,'me'); history.push({role:'user',content:t});
  send.disabled=true; const wait=add('…','bot');
  try{
    const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({history:history,temp:parseFloat(document.getElementById('temp').value)})});
    const j=await r.json();
    wait.textContent=j.reply||'(empty)';
    if(j.reply) history.push({role:'assistant',content:j.reply});
    if(j.stats) document.getElementById('stat').textContent=j.stats;
  }catch(e){wait.textContent='[error] '+e}
  send.disabled=false; inp.focus();
}
send.onclick=go;
inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();go()}});
document.getElementById('temp').addEventListener('input',e=>{document.getElementById('tv').textContent=e.target.value});
inp.focus();
</script></body></html>"""

def build_prompt(history):
    lines = []
    for h in history[-8:]:
        role = 'User' if h['role'] == 'user' else 'Assistant'
        lines.append(role + ': ' + h['content'].strip())
    return chr(10).join(lines) + chr(10) + 'Assistant: '

def clean(text):
    for marker in [NL + "User:", NL + NL + "User:", NL + "U:"]:
        i = text.find(marker)
        if i != -1:
            text = text[:i]
    text = text.replace("<|endoftext|>", "")
    t = text.strip()
    for pre in ("Assistant:", "assistant:"):
        if t.startswith(pre):
            t = t[len(pre):].strip()
    for frag in ("User:", "user:", "Assistant:", "assistant:"):
        j = t.find(frag)
        if 0 < j < 40:
            t = t[:j].strip()
    return t.strip()

def log_turn(hist, reply, secs, ntok):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.datetime.now().isoformat(timespec="seconds"),
                                "history": hist, "reply": reply,
                                "secs": round(secs, 2), "tokens": ntok}, ensure_ascii=False) + NL)
    except Exception as e:
        print("log fail", e, flush=True)

@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")

@app.post("/chat")
def chat():
    data = request.get_json(force=True) or {}
    hist = data.get("history") or []
    try:
        temp = float(data.get("temp", 0.6))
    except Exception:
        temp = 0.6
    temp = max(0.2, min(1.2, temp))

    prompt = build_prompt(hist)
    ids = tok.encode(prompt)[-BLOCK + 1:]
    idx = torch.tensor([ids], dtype=torch.long, device=DEV)

    t0 = time.time()
    text, gen_len = "", 0
    for attempt in range(3):
        with torch.inference_mode():
            out = model.generate(idx, max_new_tokens=MAX_NEW, temperature=min(1.1, temp + 0.18 * attempt),
                                 top_k=30, repetition_penalty=1.05, eos_token_id=0)
        gen = out[0].tolist()[len(ids):]
        text = clean(tok.decode(gen))
        gen_len = len(gen)
        if text and not BAD_ID.search(text) and not CLICHE.search(text):
            break
        prompt2 = FEWSHOT + NL + NL + "User: " + (hist[-1]["content"] if hist else "") + NL + "Assistant:"
        ids = tok.encode(prompt2)[-BLOCK + 1:]
        idx = torch.tensor([ids], dtype=torch.long, device=DEV)
    if not text or BAD_ID.search(text) or CLICHE.search(text):
        text = FALLBACKS[int(time.time()) % len(FALLBACKS)]

    dt = time.time() - t0
    log_turn(hist, text, dt, gen_len)
    return jsonify({"reply": text, "stats": "236M · 512 ctx · %.1fs · %d tok" % (dt, gen_len)})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True)
