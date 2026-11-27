# 三模型全量对比（scale × θ × model 扫描）

规模 ['small', 'medium']，θ∈['0', '0.15', '0.3', '0.45', '0.6']，每格 30 种子 × 20 参与者，source=synthetic，min_cand=5，provider=siliconflow，no-pad（只计模型自选）。

## 按模型聚合（跨所有 scale/θ 平均）

| 模型 | 格数 | 平均 hit_rate | 平均近似比 | 总 token |
|---|---:|---:|---:|---:|
| deepseek-ai/DeepSeek-V4-Flash | 10 | 0.822 | 0.969 | 1,784,713 |
| deepseek-ai/DeepSeek-V3.2 | 10 | 0.768 | 0.966 | 1,549,929 |
| Qwen/Qwen3.8-27B | 10 | 0.798 | 0.967 | 1,858,506 |

## 逐格明细

| scale | θ | 模型 | hit_rate | 近似比 | token | 失败率 | 解析重试 |
|---|---:|---|---:|---:|---:|---:|---:|
| medium | 0.00 | Qwen/Qwen3.8-27B | 0.875 | 0.993 | 255,203 | 0.015 | 12 |
| medium | 0.00 | deepseek-ai/DeepSeek-V3.2 | 0.861 | 0.992 | 137,404 | 0.610 | 488 |
| medium | 0.00 | deepseek-ai/DeepSeek-V4-Flash | 0.928 | 0.994 | 231,291 | 0.000 | 0 |
| medium | 0.15 | Qwen/Qwen3.8-27B | 0.774 | 0.946 | 112,138 | 0.848 | 678 |
| medium | 0.15 | deepseek-ai/DeepSeek-V3.2 | 0.833 | 0.989 | 94,938 | 0.885 | 708 |
| medium | 0.15 | deepseek-ai/DeepSeek-V4-Flash | 0.873 | 0.993 | 188,098 | 0.280 | 224 |
| medium | 0.30 | Qwen/Qwen3.8-27B | 0.908 | 0.995 | 85,930 | 1.000 | 800 |
| medium | 0.30 | deepseek-ai/DeepSeek-V3.2 | 0.933 | 0.990 | 77,170 | 1.000 | 800 |
| medium | 0.30 | deepseek-ai/DeepSeek-V4-Flash | 0.933 | 0.993 | 77,131 | 1.000 | 800 |
| medium | 0.45 | Qwen/Qwen3.8-27B | 0.808 | 0.990 | 85,930 | 1.000 | 800 |
| medium | 0.45 | deepseek-ai/DeepSeek-V3.2 | 0.875 | 0.990 | 77,179 | 1.000 | 800 |
| medium | 0.45 | deepseek-ai/DeepSeek-V4-Flash | 0.933 | 0.993 | 77,125 | 1.000 | 800 |
| medium | 0.60 | Qwen/Qwen3.8-27B | 0.900 | 0.995 | 85,962 | 1.000 | 800 |
| medium | 0.60 | deepseek-ai/DeepSeek-V3.2 | 0.867 | 0.995 | 77,173 | 1.000 | 800 |
| medium | 0.60 | deepseek-ai/DeepSeek-V4-Flash | 0.967 | 0.995 | 77,113 | 1.000 | 800 |
| small | 0.00 | Qwen/Qwen3.8-27B | 0.758 | 0.948 | 246,655 | 0.000 | 0 |
| small | 0.00 | deepseek-ai/DeepSeek-V3.2 | 0.696 | 0.942 | 227,178 | 0.000 | 0 |
| small | 0.00 | deepseek-ai/DeepSeek-V4-Flash | 0.721 | 0.944 | 226,806 | 0.000 | 0 |
| small | 0.15 | Qwen/Qwen3.8-27B | 0.744 | 0.947 | 246,655 | 0.000 | 0 |
| small | 0.15 | deepseek-ai/DeepSeek-V3.2 | 0.693 | 0.942 | 227,118 | 0.000 | 0 |
| small | 0.15 | deepseek-ai/DeepSeek-V4-Flash | 0.725 | 0.943 | 226,800 | 0.000 | 0 |
| small | 0.30 | Qwen/Qwen3.8-27B | 0.759 | 0.948 | 246,687 | 0.000 | 0 |
| small | 0.30 | deepseek-ai/DeepSeek-V3.2 | 0.652 | 0.940 | 227,106 | 0.000 | 0 |
| small | 0.30 | deepseek-ai/DeepSeek-V4-Flash | 0.721 | 0.947 | 226,767 | 0.000 | 0 |
| small | 0.45 | Qwen/Qwen3.8-27B | 0.697 | 0.947 | 246,668 | 0.000 | 0 |
| small | 0.45 | deepseek-ai/DeepSeek-V3.2 | 0.632 | 0.946 | 227,103 | 0.000 | 0 |
| small | 0.45 | deepseek-ai/DeepSeek-V4-Flash | 0.702 | 0.945 | 226,791 | 0.000 | 0 |
| small | 0.60 | Qwen/Qwen3.8-27B | 0.760 | 0.956 | 246,678 | 0.000 | 0 |
| small | 0.60 | deepseek-ai/DeepSeek-V3.2 | 0.635 | 0.937 | 177,560 | 0.327 | 260 |
| small | 0.60 | deepseek-ai/DeepSeek-V4-Flash | 0.715 | 0.947 | 226,791 | 0.000 | 0 |
