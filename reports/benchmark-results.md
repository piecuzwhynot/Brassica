# Cauliflower 评测汇总（2026-12-11）

> **2026-12-18 说明**：下面第 2 节是 bench3 的结果，已作废（没有长度归一化，WinoGrande 有 bug）。
> 当前标准是 bench4，V3 结果见 [docs/bench4-v3.json](../docs/bench4-v3.json)：HellaSwag 33.5、ARC-Easy 18.5、WinoGrande 50.5、OpenBookQA 30.5、SciQ 26.0、BoolQ 39.0（多数接近随机）。
> 第 1 节的 8 类 rubric 是关键词/规则打分；更严格的 200 题 gold set 上，V3 基线为平均 0.295、差评 51%（见 [docs/gold-base-v3.json](../docs/gold-base-v3.json)）。

## 1. 8 类行为评测（120 token，3 样本）

| 类别 | V1 (236M) | V2 (236M) | V3 (236M) |
|---|---|---|---|
| story | 8.0 | 10.0 | 8.7 |
| hard（共情） | 3.3 | 0.0 | **8.7** |
| identity | 5.3 | 9.7 | **9.0** |
| honesty | 4.7 | 0.0 | **8.0** |
| facts | 2.0 | 2.0 | 4.7 |
| code | 0.0 | 0.0 | 0.0 |
| understanding | 1.7 | 7.8 | 5.6 |
| reasoning | 3.3 | 2.2 | 2.8 |
| **overall** | 3.5 | 4.0 | **5.9** |
| **chat** | 5.3 | 4.9 | **8.6** |
| **complete %** | — | 59.1 | **71.2** |

## 2. 标准 benchmark（本地，200 样本/任务）

| 任务 | V1 | V2 | V3 | 随机基线 |
|---|---|---|---|---|
| BLiMP（语法） | **78.1** | 74.6 | 75.6 | 50 |
| HellaSwag | 35.5 | 36.0 | 34.0 | 25 |
| ARC-Easy | 36.0 | 34.0 | 36.0 | 25 |
| WinoGrande | **66.0** | 62.0 | 62.0 | 50 |
| OpenBookQA | 13.0 | 18.5 | 14.5 | 25 |
| SciQ | 25.0 | 27.5 | 23.5 | 25 |
| BoolQ | 39.5 | 38.5 | 39.0 | 50 |
| WikiText-103 ppl | **13.52** | 14.98 | 14.63 | — |

LAMBADA 未采用：当前实现只比较首个 token，结果恒为 0，指标不可信。

## 3. 结论

- V3 的聊天能力大幅提升：hard 0 → 8.7，honesty 0 → 8.0，complete 59% → 71%
- 标准 benchmark 基本持平：语法略低于 V1，知识类仍接近随机
- 说明：这一轮提升来自**数据清洗 + 对话占比**，不是模型容量