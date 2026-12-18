# File index

Last updated: 2026-12-18 (cleaned: local file paths removed; content otherwise unchanged)

## Public
- GitHub code, reports, weights release: https://github.com/piecuzwhynot/Brassica
- Hugging Face weights: https://huggingface.co/piecuzwhynot/Brassica-Cauliflower-V3
- GitHub release: https://github.com/piecuzwhynot/Brassica/releases/tag/v1.0-cauliflower-v3

## What is in this repository

| Path | Contents |
|---|---|
| `src/` | model, training loop, tokenizer, data loader, device selection |
| `scripts/evaluate.py` | 8-category behavioural rubric (keyword/rule based) |
| `scripts/bench3.py` | earlier standard benchmarks (superseded, see below) |
| `scripts/bench4.py` | current standard benchmarks (length-normalised scoring, WinoGrande fixed) |
| `scripts/eval_gold.py` | gold-set evaluation: generate answers, grade against reference answers |
| `scripts/` (other) | data cleaning, corpus building, tokenisation, SFT and V3.1 corpus scripts |
| `app/app.py` | local Flask chat UI |
| `data/gold_set_200.jsonl` | fixed 200-question gold set with reference answers |
| `data/gold_base_v3b.csv` | V3 answers on the gold set, with grades |
| `data/persona_sft.jsonl`, `data/identity_block_v2.txt`, `data/identity_block_v4.txt` | persona / identity data |
| `data/v31_manifest.json` | V3.1 corpus token counts and sha256 |
| `docs/bench4-v3.json` | bench4 results for V3 |
| `docs/gold-base-v3.json` | gold-set baseline for V3 (summary + every graded answer) |
| `docs/persona.md` | persona / tone card |
| `docs/v3.1-recipe.md` | V3.1 training recipe |
| `docs/v3.1-launch-checklist.md` | V3.1 launch checklist |
| `docs/v3.1-status-experiment-first.md` | V3.1 status: experiment-first decision |
| `docs/modular-specialist-ai*.md` | Modular Specialist AI concept notes |
| `reports/` | technical report (EN + ZH) and earlier benchmark summary (bench3 numbers) |

Other files (training corpora, V3.1 corpus, full training checkpoints, chat-platform logs)
are kept outside this repository.

## Benchmarks (current truth)
- Gold set (200 questions, reference-graded): [docs/gold-base-v3.json](gold-base-v3.json), [data/gold_base_v3b.csv](../data/gold_base_v3b.csv)
  - V3 baseline: overall 0.295, bad 51%
  - identity 0.283, empathy 0.388, honesty 0.283, facts 0.183, clarify 0.283, format 0.312
- bench4 (fixed MC scoring, 200): [docs/bench4-v3.json](bench4-v3.json); mostly chance level.
  - HellaSwag 33.5, ARC-Easy 18.5, WinoGrande 50.5, OpenBookQA 30.5, SciQ 26.0, BoolQ 39.0
- Old bench3 numbers are superseded (no length normalisation, WinoGrande bug).

## V3.1 status and next steps
- Training is experiment-first (see [docs/v3.1-status-experiment-first.md](v3.1-status-experiment-first.md)):
  V3.1 will be trained after changes that verifiably lower training/deployment cost are validated.
  The earlier plan to start V3.1 on 12/19 after the Colab units refresh is on hold.
- The V3.1 corpus (4,347,220,275 training tokens, 20M validation tokens) stays ready as the fallback baseline.
- After V3.1: rerun gold set + bench4; compare with V3.
- Persona: persona_sft.jsonl ready; apply as SFT after V3.1.
