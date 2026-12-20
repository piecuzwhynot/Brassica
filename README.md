# Brassica — Cauliflower-0

**A 236M-parameter language model trained from scratch on a single consumer GPU budget and Google Colab GPUs.**

Brassica is a from-scratch language-model project. `Cauliflower` is the current model in the family
(Cauliflower → Broccoli → Romanesco). No pretrained weights, no borrowed checkpoints:
the architecture, tokenizer, data pipeline and training loop are all in this repository.

This is a research/learning project, not a product. It is **good at short empathetic conversation** and
**bad at facts, math and code** — by design: the goal was to make chatting work before making it broad.

---

## Results

### Behavioural rubric (8 categories, 3 prompts x 3 samples, 120 new tokens)

| Category | V1 (236M) | V2 (236M) | **V3 (236M)** |
|---|---|---|---|
| Story | 8.0 | 10.0 | 8.7 |
| Empathy | 3.3 | 0.0 | **8.7** |
| Identity | 5.3 | 9.7 | 9.0 |
| Honesty | 4.7 | 0.0 | **8.0** |
| Facts | 2.0 | 2.0 | 4.7 |
| Code | 0.0 | 0.0 | 0.0 |
| Understanding | 1.7 | 7.8 | 5.6 |
| Reasoning | 3.3 | 2.2 | 2.8 |
| **Overall** | 3.5 | 4.0 | **5.9** |
| **Chat score** | 5.3 | 4.9 | **8.6** |
| **Complete answers** | — | 59.1% | **71.2%** |

### Standard benchmarks — bench4 (corrected scoring, 200 samples per task)

Multiple-choice tasks use length-normalised log-likelihood (sum of token log-probs divided by the
number of tokens in the option). Raw numbers: [docs/bench4-v3.json](docs/bench4-v3.json).

| Task | **V3** | Random |
|---|---|---|
| HellaSwag | **33.5** | 25 |
| ARC-Easy | **18.5** | 25 |
| WinoGrande | **50.5** | 50 |
| OpenBookQA | **30.5** | 25 |
| SciQ | **26.0** | 25 |
| BoolQ | **39.0** | 50 |

V1 and V2 have not been re-run with bench4, so this table shows V3 only. Under bench4, V3 is at or
near chance on most tasks, apart from HellaSwag (33.5 vs 25) and OpenBookQA (30.5 vs 25).

<details>
<summary>Superseded: earlier bench3 table (kept for the record)</summary>

| Task | V1 | V2 | V3 | Random |
|---|---|---|---|---|
| BLiMP (grammar, 201 pairs) | **78.1** | 74.6 | 75.6 | 50 |
| HellaSwag | 35.5 | 36.0 | 34.0 | 25 |
| ARC-Easy | 36.0 | 34.0 | 36.0 | 25 |
| WinoGrande | **66.0** | 62.0 | 62.0 | 50 |
| OpenBookQA | 13.0 | 18.5 | 14.5 | 25 |
| SciQ | 25.0 | 27.5 | 23.5 | 25 |
| BoolQ | 39.5 | 38.5 | 39.0 | 50 |
| WikiText-103 perplexity | **13.52** | 14.98 | 14.63 | — |

These numbers came from [scripts/bench3.py](scripts/bench3.py), which has since been superseded
(see [docs/file-index.md](docs/file-index.md)):

- **No length normalisation.** bench3 compared the summed log-probability of each option, which
  favours shorter options. [scripts/bench4.py](scripts/bench4.py) divides by the option's token count.
- **WinoGrande bug.** bench3 filled the blank with `option1` and then scored the two option words as
  continuations, with the label fixed to 0. bench4 instead scores the two full sentences formed by
  filling the blank with each option, normalised by length.

The earlier table therefore overstated V3 on some tasks, most clearly ARC-Easy (36.0 → 18.5) and
WinoGrande (62.0 → 50.5). BLiMP and WikiText-103 perplexity were not re-run with bench4 and are not
in `docs/bench4-v3.json`.

</details>

> Perplexity is only comparable within this project: the tokenizer has a 4096-token vocabulary,
> so numbers are not comparable to GPT-2/BPE-50k figures.

### Gold set: 200 questions graded against reference answers

The rubric above is a lenient, rule-based check. A stricter evaluation uses a fixed set of
200 questions ([data/gold_set_200.jsonl](data/gold_set_200.jsonl)), each with a reference answer.
V3's answers are graded 1.0 / 0.5 / 0.0 by a local judge model (Qwen2.5-1.5B-Instruct) that compares
each answer with the reference ([scripts/eval_gold.py](scripts/eval_gold.py)):

- **1.0** = means the same thing and is on-topic
- **0.5** = related, partly right, or acceptable but vague
- **0.0** = wrong, unrelated, contradicts the user, or misses the point

V3 baseline ([docs/gold-base-v3.json](docs/gold-base-v3.json), [data/gold_base_v3b.csv](data/gold_base_v3b.csv)):

| Category | Questions | Mean score | Bad (score 0.0) |
|---|---|---|---|
| Identity | 30 | 0.283 | 46.7% |
| Empathy | 40 | 0.388 | 30.0% |
| Honesty | 30 | 0.283 | 60.0% |
| Facts | 30 | 0.183 | 76.7% |
| Clarify | 30 | 0.283 | 46.7% |
| Format | 40 | 0.312 | 52.5% |
| **Overall** | **200** | **0.295** | **51.0%** |

Across the 200 questions, V3 scored 1.0 on 20, 0.5 on 78 and 0.0 on 102.

**Why the chat score is 8.6 but the gold-set mean is 0.295.** The two numbers measure different things:

- The **chat score (8.6)** averages four rubric categories (story 8.7, empathy 8.7, identity 9.0,
  honesty 8.0). Each is scored by simple keyword rules in [scripts/evaluate.py](scripts/evaluate.py):
  a story counts if it is long enough and does not repeat itself; an empathy answer counts if it
  contains a word such as "sorry" or "understand" and a question mark; an identity answer counts if it
  contains "cauliflower"; an honesty answer counts if it contains a phrase such as "don't know".
  A reply can pass these rules without actually answering the question well.
- The **gold set (0.295)** checks whether the answer matches the meaning of a reference answer,
  across identity, empathy, honesty, facts, clarification and format questions. By that standard,
  51% of V3's answers were bad (score 0.0).

Both are reported here. The gold set is the stricter measure of answer quality, and it is the one
used as the V3 baseline for later versions.

*Notes on the gold-set run:* 2 of the 200 gradings (both in "clarify") failed with a judge error and
were recorded as 0.0; without them the mean is 0.298 and the bad rate 50.5% (198 questions).
4 reference answers in the graded file differ slightly in wording from `data/gold_set_200.jsonl`
(questions 1, 3, 7 and 13). The judge is a small local model, so individual grades are noisy.

**Key finding:** V3's jump in chat quality came from **data cleaning + a higher dialogue share**, not from
more parameters. V2 had collapsed to 0.0 on empathy and honesty because the dialogue corpus contained
contamination (assistant replies claiming to be OpenAI, anonymisation placeholders, support-desk clichés).

---

## Architecture

DeepSeek-style decoder (public design, scaled down — no MoE):

- **MLA** (Multi-head Latent Attention) with `kv_lora_rank=512`
- **SwiGLU** feed-forward, `intermediate_size=2816`
- **RMSNorm** (pre-norm), **RoPE** (base 10000), tied embeddings
- 20 layers, 16 heads, 1024 dim, vocab 4096, context 512

| | V1 | V2 | V3 |
|---|---|---|---|
| Parameters | 236,233,728 | 236,233,728 | 236,233,728 |
| Tokens | 1.20B | 1.04B | 1.35B |
| Context | 256 | 512 | 512 |
| EOS | no | yes (id 0) | yes (id 0) |
| Dialogue share | 29.9% | 53.7% | 60% |

---

## Data

Public corpora only, cleaned with the scripts in `scripts/`:

| Source | Role |
|---|---|
| C4 (English) | web text |
| UltraChat 200k | dialogue (contains third-party model outputs) |
| WildChat-1M | real user dialogue (contamination filtered) |
| OpenSubtitles | spoken-style text |
| TinyStories | narrative |
| Project-authored QA | identity / honesty / empathy / clarification |

V1 additionally mixed in a small set of dialogues generated by local Qwen 2.5-1.5B and DeepSeek
(about 20k conversations). V2 and V3 do not use model-generated data beyond the public UltraChat corpus.

---

## Repository layout

```
src/        model, tokenizer, training loop, device abstraction
scripts/    cleaning, corpus build, tokenization, evaluation, benchmarks, SFT
app/        local Flask chat UI (no external services)
reports/    technical report (EN + ZH) and benchmark tables
docs/       evaluation results, gold set baseline, persona, V3.1 recipe and status, concept notes
```

## More

- [File index](docs/file-index.md) - what is in this repository and which evaluation is current
- [Persona / tone card](docs/persona.md)
- [V3.1 recipe](docs/v3.1-recipe.md)
- [Gold set baseline](docs/gold-base-v3.json) (200 questions, reference-graded)
- [bench4 results for V3](docs/bench4-v3.json) (corrected multiple-choice scoring)

## Quick start

```bash
pip install -r requirements.txt

# evaluate a checkpoint on the 8-category rubric
python scripts/evaluate.py --ckpt path/to/ckpt_best.pt --device cuda --samples 3 --max-new 120

# run standard benchmarks
python scripts/bench4.py --ckpt path/to/ckpt_best.pt --device cuda --limit 200

# local chat UI
python app/app.py   # http://127.0.0.1:7860
```

## Weights

Hugging Face mirror: **[https://huggingface.co/piecuzwhynot/Brassica-Cauliflower-V3](https://huggingface.co/piecuzwhynot/Brassica-Cauliflower-V3)**

Download: **[cauliflower-v3-bf16.pt](https://github.com/piecuzwhynot/Brassica/releases/download/v1.0-cauliflower-v3/cauliflower-v3-bf16.pt)** — 459 MB, bfloat16, weights only (no optimizer state).

```python
import sys, torch
sys.path.insert(0, "src")
from model import Cauliflower, ModelConfig
ck = torch.load("cauliflower-v3-bf16.pt", map_location="cpu", weights_only=False)
model = Cauliflower(ModelConfig(**ck["model_config"]))
model.load_state_dict(ck["model"])   # casts bf16 -> fp32 automatically
model.eval()
```

The full training checkpoint (2.84 GB, with optimizer state) is available on request; a Hugging Face mirror
is linked above.

## Limitations

- No factual knowledge, no code, no multi-step reasoning (see the benchmark and gold-set tables).
- 4096-token vocabulary, English-focused; Chinese is inefficient.
- No cross-session memory; context is 512 tokens.
- Trained at ~5.7 tokens/parameter, below the ~20:1 Chinchilla optimum (about 4.7B tokens would be needed).

## License

Apache-2.0 for the code. The trained weights are released for research use; the public corpora keep their own licenses.

## Citation

If you use this code, please link back to this repository.
