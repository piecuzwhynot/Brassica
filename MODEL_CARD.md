# Model Card — Cauliflower V3 (Brassica)

## Overview
- **Model**: Cauliflower V3, 236,233,728 parameters
- **Family**: Brassica (Cauliflower → Broccoli → Romanesco)
- **Type**: decoder-only Transformer with MLA (DeepSeek-style, dense, no MoE)
- **Languages**: English (primary); Chinese is inefficient (4096-token BPE)
- **Context**: 512 tokens
- **Training**: 1.35B tokens (5.7 tokens/parameter), 1x A100 40GB, ~8.5 GPU hours
- **Tokenizer**: byte-level BPE, 4096 tokens, `<|endoftext|>` = id 0

## Intended use
Short-form conversation: greetings, small talk, emotional support, honest "I don't know" answers.
Local experimentation and research on small-model behaviour.

## Out of scope
Factual QA, mathematics, code generation, long-document reasoning, tool use, any production or safety-critical use.

## Training data
C4 (English), UltraChat 200k, WildChat-1M (contamination filtered), TinyStories, OpenSubtitles,
and project-authored identity/honesty/empathy/clarification pairs.

## Evaluation
See `reports/benchmark-results.md` and the technical report in `reports/`.

## Known biases and risks
- Inherits web and dialogue biases from C4/UltraChat/WildChat.
- Can produce confident-sounding but wrong statements; the honesty behaviour is partial.
- Not safety-tuned; may produce inappropriate content if prompted.
- No PII filtering guarantee beyond the cleaning scripts.

## License
Code Apache-2.0; weights for research use.
