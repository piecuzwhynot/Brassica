# Where everything is

Last updated: 2026-12-15

## Public
- GitHub code, reports, weights release: https://github.com/piecuzwhynot/Brassica
- Hugging Face weights: https://huggingface.co/piecuzwhynot/Brassica-Cauliflower-V3
- GitHub release: https://github.com/piecuzwhynot/Brassica/releases/tag/v1.0-cauliflower-v3

## Local (this PC)
- Code, scripts, docs: C:\Cauliflower-0\
  - src/: model.py, train.py, tokenizer.py, data.py, device.py
  - scripts/: eval_gold.py, bench4.py, train_sft_pilot.py, eval_quality.py, build_persona_sft.py
  - docs/: VERSIONS.md, V3.1-RECIPE.md, V3.1-LAUNCH-CHECKLIST.md, RECIPE-PLAN-100UNITS.md, TARGET-300UNITS.md, PERSONA.md, GOLD_base_v3b.json
  - data/: bpe4096.json, gold_set_200.jsonl, persona_sft.jsonl, sft_pilot.jsonl
  - runs_sft/: ckpt_sft_pilot.pt (V3 + 30k SFT pilot; no measurable gain)
- Chat platform (Phase A/C): C:\Brassica-UI\
  - app.py, accounts.py, validator.py, config.json, restart.bat, start_all.bat
  - data\app.db, logs\chat.jsonl, logs\feedback.jsonl, logs\batches\*.csv
- V3.1 training corpus (built 2026-12-15): C:\Cauliflower-0-data\v31\
  - train_v31b.bin (4.3586B tokens, 8.718 GB), val_v31.bin (20M tokens)
- Original corpora: D:\Cauliflower-0-data\ (raw, corpora2, chat, next)
- V3 checkpoint: D:\Cauliflower 1 V3\ckpt_best.pt (full training ckpt, 2.84 GB)

## Google Drive (G:)
- G:\My Drive\Cauliflower\v31\train_v31b.bin, val_v31.bin
- G:\My Drive\Cauliflower\v31_train.ipynb
- G:\My Drive\Cauliflower\cauliflower_code_v31.zip
- G:\My Drive\Cauliflower\runs_v3\ (V3 checkpoints/logs)

## iCloud
- C:\Users\user\iCloudDrive\Cauliflower-0\
  - Cauliflower-Technical-Report-EN.docx
  - Cauliflower-技术报告-专业版.docx
  - Cauliflower-证据包-20261209.zip
  - GOLD_base_v3b.csv (gold set with V3 answers)
  - Modular_Specialist_AI_Concept-EN.docx / .md
  - Brassica-测试平台-规格-20261211.md
  - Brassica-配方实验计划-100units.md

## Benchmarks (current truth)
- Gold set (200 q, reference-graded): C:\Cauliflower-0\docs\GOLD_base_v3b.json
  - V3 baseline: overall 0.295, bad 51%
  - identity 0.283, empathy 0.388, honesty 0.283, facts 0.183, clarify 0.283, format 0.312
- bench4 (fixed MC scoring, 200): docs/BENCH4_V3.json; mostly chance level.
- Old bench3 numbers are superseded (no length normalisation, WinoGrande bug).

## Next steps
- 12/19: Colab units refresh; run v31_train.ipynb on G4 (4.36B tokens, ~274 units).
- After V3.1: rerun gold set + bench4; compare with V3.
- Persona: persona_sft.jsonl ready; apply as SFT after V3.1.
