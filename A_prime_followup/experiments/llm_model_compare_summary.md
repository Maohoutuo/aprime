# 三模型 LLM 候选生成器对比（**已被全量结果取代，仅作历史记录**）

> **重要更正**：本文件最初基于 **1 个种子 × 20 参与者**的冒烟测试，结论是
> "DeepSeek-V3.2 命中率 0.500，比另外两个模型低 0.333"。该结论**不可采信**：
> 单种子样本量过小。全量实验（5 种子 × 20 参与者 × 2 规模 × 5 个 θ，共 50 对配对）
> 显示真实差距只有 **+0.064**（V4-Flash 0.845 vs V3.2 0.781）。
> 正式结论请看 `aprime/results/llm_three_model/llm_three_model_analysis.md`。

## 原始冒烟数据（n=1 种子，仅作链路验证）

| 模型 | hit_rate | 近似比 | 实发调用 | token | 耗时(s) |
|---|---|---:|---:|---:|---:|
| deepseek-ai/DeepSeek-V4-Flash | 0.833 | 0.950 | 0（缓存） | 7,521 | 0.0 |
| deepseek-ai/DeepSeek-V3.2 | 0.500 | 0.950 | 20 | 7,530 | 61.9 |
| Qwen/Qwen3.8-27B | 0.833 | 0.950 | 20 | 8,180 | 32.5 |

这次跑的核心价值是**验证链路可通**（key 有效、HTTP 通、返回可解析、缓存生效），
不是模型排序——单种子下 0.500 与 0.833 的差异完全在抽样噪声范围内。

## 全量结果（可采信）

详见 `aprime/results/llm_three_model/llm_three_model_analysis.md`，要点：

* 只有 **V4-Flash 优于 V3.2** 在统计上站得住（配对 t，p=0.004；剔除补齐后 p=0.0005）。
* V4-Flash 与 Qwen-27B 的差异**不显著**（p=0.42；剔除补齐后 p=0.135）。
* V3.2 与 Qwen-27B 的差异也不显著（p=0.10）。
* **补齐率是必须披露的混淆因素**：V4-Flash 有 **49.2%** 的选择需要 fallback 补齐，
  V3.2 为 20.3%，Qwen 仅 1.3%。

## 复现命令

```powershell
py -3.14 A_prime_followup\experiments\run_three_model_sweep.py
py -3.14 A_prime_followup\experiments\analyze_three_model.py
```
