# Brassica — Cauliflower-0

**一个从零训练、约 2.36 亿参数的小型语言模型。**

项目名 **Brassica**（芸苔属），当前模型叫 **Cauliflower**（花椰菜）。没有预训练权重、没有调用商业 API 做批量蒸馏，
架构、分词器、数据管线和训练循环全部在本仓库。

这是一个研究与学习项目，不是产品。它**擅长简短的共情对话**，**不擅长事实、数学和代码**——
这是刻意的取舍：先把"会聊天"做好，再谈"什么都会"。

## 结果

### 8 类行为评测（每类 3 个 prompt × 3 次采样，120 token）

| 类别 | V1 | V2 | **V3** |
|---|---|---|---|
| 故事 | 8.0 | 10.0 | 8.7 |
| 共情 | 3.3 | 0.0 | **8.7** |
| 身份 | 5.3 | 9.7 | 9.0 |
| 诚实 | 4.7 | 0.0 | **8.0** |
| 事实 | 2.0 | 2.0 | 4.7 |
| 代码 | 0.0 | 0.0 | 0.0 |
| 理解 | 1.7 | 7.8 | 5.6 |
| 推理 | 3.3 | 2.2 | 2.8 |
| **总分** | 3.5 | 4.0 | **5.9** |
| **聊天分** | 5.3 | 4.9 | **8.6** |
| **完整回答率** | — | 59.1% | **71.2%** |

### 标准 benchmark（每任务 200 样本，BLiMP 201 对）

| 任务 | V1 | V2 | V3 | 随机 |
|---|---|---|---|---|
| BLiMP（语法） | **78.1** | 74.6 | 75.6 | 50 |
| HellaSwag | 35.5 | 36.0 | 34.0 | 25 |
| ARC-Easy | 36.0 | 34.0 | 36.0 | 25 |
| WinoGrande | **66.0** | 62.0 | 62.0 | 50 |
| OpenBookQA | 13.0 | 18.5 | 14.5 | 25 |
| SciQ | 25.0 | 27.5 | 23.5 | 25 |
| BoolQ | 39.5 | 38.5 | 39.0 | 50 |
| WikiText-103 困惑度 | **13.52** | 14.98 | 14.63 | — |

> 困惑度只在项目内部可比：词表只有 4096，不能和 GPT-2（5 万词表）的数字直接比较。

**关键发现**：V3 的提升来自**数据清洗 + 提高对话占比**，不是参数变多。
V2 的共情和诚实掉到 0，是因为对话语料里混入了污染（自称 OpenAI、脱敏占位符、客服套话）。

## 架构

DeepSeek 公开文档中的解码器结构（缩小版，无 MoE）：

- **MLA**（多头潜在注意力），`kv_lora_rank=512`
- **SwiGLU** 前馈，`intermediate_size=2816`
- **RMSNorm**（pre-norm）、**RoPE**（base 10000）、权重绑定
- 20 层 / 16 头 / 1024 维 / 词表 4096 / 上下文 512

## 数据

只用公开语料，清洗脚本在 `scripts/`：

| 来源 | 用途 |
|---|---|
| C4（英文） | 网页文本 |
| UltraChat 200k | 对话（含第三方模型输出） |
| WildChat-1M | 真实用户对话（已过滤污染） |
| OpenSubtitles | 口语风格 |
| TinyStories | 叙事 |
| 自建 QA | 身份 / 诚实 / 共情 / 澄清 |

V1 还混入了少量本地 Qwen 2.5-1.5B 与 DeepSeek 生成的对话（约 2 万条）；V2、V3 除公开的 UltraChat 外不再使用模型生成数据。

## 快速开始

```bash
pip install -r requirements.txt
python scripts/evaluate.py --ckpt path/to/ckpt_best.pt --device cuda --samples 3 --max-new 120
python scripts/bench3.py --ckpt path/to/ckpt_best.pt --device cuda --limit 200
python app/app.py   # http://127.0.0.1:7860
```

## 权重

Hugging Face 镜像：**[https://huggingface.co/piecuzwhynot/Brassica-Cauliflower-V3](https://huggingface.co/piecuzwhynot/Brassica-Cauliflower-V3)**\n\n下载：**[cauliflower-v3-bf16.pt](https://github.com/piecuzwhynot/Brassica/releases/download/v1.0-cauliflower-v3/cauliflower-v3-bf16.pt)** —— 459 MB，bfloat16，仅权重（不含优化器状态）。

```python
import sys, torch
sys.path.insert(0, "src")
from model import Cauliflower, ModelConfig
ck = torch.load("cauliflower-v3-bf16.pt", map_location="cpu", weights_only=False)
model = Cauliflower(ModelConfig(**ck["model_config"]))
model.load_state_dict(ck["model"])   # 自动把 bf16 转成 fp32
model.eval()
```

完整训练 checkpoint（2.84 GB，含优化器）可按需提供；Hugging Face 镜像发布后会在这里补链接。

## 限制

- 没有事实知识、不会写代码、不会多步推理（见 benchmark 表）
- 词表 4096，以英文为主，中文效率低
- 无跨会话记忆，上下文 512 tokens
- 训练量约 5.7 tokens/参数，低于 Chinchilla 最优的 ~20:1（约需 47 亿 tokens）

## 许可

代码 Apache-2.0。权重供研究使用；各公开语料遵循其原始许可。
