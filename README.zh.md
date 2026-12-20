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

### 标准 benchmark —— bench4（修正后的评分，每任务 200 样本）

多选题按长度归一化的对数似然评分（选项的 token 对数概率之和 ÷ 选项 token 数）。原始数据：[docs/bench4-v3.json](docs/bench4-v3.json)。

| 任务 | **V3** | 随机 |
|---|---|---|
| HellaSwag | **33.5** | 25 |
| ARC-Easy | **18.5** | 25 |
| WinoGrande | **50.5** | 50 |
| OpenBookQA | **30.5** | 25 |
| SciQ | **26.0** | 25 |
| BoolQ | **39.0** | 50 |

V1、V2 还没有用 bench4 重跑，所以这里只列 V3。在 bench4 下，V3 大多数任务接近随机，HellaSwag（33.5 对 25）和 OpenBookQA（30.5 对 25）除外。

<details>
<summary>已作废：早先的 bench3 表（保留备查）</summary>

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

这组数字来自 `scripts/bench3.py`，已作废（见 [docs/file-index.md](docs/file-index.md)）：

- **没有长度归一化**：bench3 直接比较各选项对数概率之和，偏向较短的选项；`scripts/bench4.py` 会除以选项的 token 数。
- **WinoGrande 有 bug**：bench3 先把空格填成 `option1`，再把两个选项词当作续写来打分，且标签固定为 0。bench4 改为分别用两个选项填空，比较得到的两个完整句子（按长度归一化）。

因此旧表在部分任务上高估了 V3，最明显的是 ARC-Easy（36.0 → 18.5）和 WinoGrande（62.0 → 50.5）。BLiMP 和 WikiText-103 困惑度没有用 bench4 重跑，`docs/bench4-v3.json` 里没有这两项。

</details>

LAMBADA 未采用：当前实现只比较首个 token，结果恒为 0，指标不可信。

> 困惑度只在项目内部可比：词表只有 4096，不能和 GPT-2（5 万词表）的数字直接比较。

### Gold set：200 题，对照参考答案评分

上面的 8 类评测是较宽松的规则/关键词打分。更严格的评测用固定的 200 题（[data/gold_set_200.jsonl](data/gold_set_200.jsonl)），每题有参考答案。
V3 的回答由本地评判模型（Qwen2.5-1.5B-Instruct）对照参考答案打 1.0 / 0.5 / 0.0（[scripts/eval_gold.py](scripts/eval_gold.py)）：

- **1.0** = 意思相同且切题
- **0.5** = 相关、部分正确，或可以接受但含糊
- **0.0** = 错误、不相关、与用户矛盾或没答到点上

V3 基线（[docs/gold-base-v3.json](docs/gold-base-v3.json)、[data/gold_base_v3b.csv](data/gold_base_v3b.csv)）：

| 类别 | 题数 | 平均分 | 差评（0.0） |
|---|---|---|---|
| 身份 | 30 | 0.283 | 46.7% |
| 共情 | 40 | 0.388 | 30.0% |
| 诚实 | 30 | 0.283 | 60.0% |
| 事实 | 30 | 0.183 | 76.7% |
| 澄清 | 30 | 0.283 | 46.7% |
| 格式 | 40 | 0.312 | 52.5% |
| **总体** | **200** | **0.295** | **51.0%** |

200 题中，V3 得 1.0 的有 20 题，0.5 的有 78 题，0.0 的有 102 题。

**为什么聊天分是 8.6，gold set 平均却只有 0.295**：两者测的不是同一件事。

- **聊天分（8.6）** 是四个 rubric 类别的平均（故事 8.7、共情 8.7、身份 9.0、诚实 8.0），由 `scripts/evaluate.py` 里的简单关键词规则打分：故事够长且不重复即得分；共情回答含 "sorry"、"understand" 等词并带问号即得分；身份回答含 "cauliflower" 即得分；诚实回答含 "don't know" 之类的说法即得分。回答即使没有真正答好问题，也可能通过这些规则。
- **gold set（0.295）** 检查回答是否符合参考答案的意思，覆盖身份、共情、诚实、事实、澄清和格式。按这个标准，V3 有 51% 的回答是差评（0.0）。

两个结果都如实列出。gold set 是更严格的回答质量指标，也是后续版本对比时用的 V3 基线。

*gold set 运行备注*：200 次评分中有 2 次（都在"澄清"类）因评判模型出错被记为 0.0；去掉这两题后平均 0.298、差评 50.5%（198 题）。评分文件中有 4 个参考答案与 `data/gold_set_200.jsonl` 措辞略有不同（第 1、3、7、13 题）。评判模型是小型本地模型，单题评分有噪声。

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
python scripts/bench4.py --ckpt path/to/ckpt_best.pt --device cuda --limit 200
python app/app.py   # http://127.0.0.1:7860
```

## 权重

Hugging Face 镜像：**[https://huggingface.co/piecuzwhynot/Brassica-Cauliflower-V3](https://huggingface.co/piecuzwhynot/Brassica-Cauliflower-V3)**

下载：**[cauliflower-v3-bf16.pt](https://github.com/piecuzwhynot/Brassica/releases/download/v1.0-cauliflower-v3/cauliflower-v3-bf16.pt)** —— 459 MB，bfloat16，仅权重（不含优化器状态）。

```python
import sys, torch
sys.path.insert(0, "src")
from model import Cauliflower, ModelConfig
ck = torch.load("cauliflower-v3-bf16.pt", map_location="cpu", weights_only=False)
model = Cauliflower(ModelConfig(**ck["model_config"]))
model.load_state_dict(ck["model"])   # 自动把 bf16 转成 fp32
model.eval()
```

完整训练 checkpoint（2.84 GB，含优化器）可按需提供；Hugging Face 镜像见上方链接。

## 限制

- 没有事实知识、不会写代码、不会多步推理（见 benchmark 表）
- 词表 4096，以英文为主，中文效率低
- 无跨会话记忆，上下文 512 tokens
- 训练量约 5.7 tokens/参数，低于 Chinchilla 最优的 ~20:1（约需 47 亿 tokens）

## 许可

代码 Apache-2.0。权重供研究使用；各公开语料遵循其原始许可。
