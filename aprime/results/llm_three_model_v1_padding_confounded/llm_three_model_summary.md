# 三模型全量对比（scale × θ × model 扫描）

规模 ['small', 'medium']，θ∈['0', '0.15', '0.3', '0.45', '0.6']，每格 5 种子 × 20 参与者，source=synthetic，provider=siliconflow。

## 按模型聚合（跨所有 scale/θ 平均）

| 模型 | 格数 | 平均 hit_rate | 平均近似比 | 总 token |
|---|---:|---:|---:|---:|
| deepseek-ai/DeepSeek-V4-Flash | 10 | 0.845 | 0.962 | 382,125 |
| deepseek-ai/DeepSeek-V3.2 | 10 | 0.781 | 0.962 | 382,491 |
| Qwen/Qwen3.8-27B | 10 | 0.824 | 0.966 | 420,678 |

## 逐格明细

| scale | θ | 模型 | hit_rate | 近似比 | token | 失败率 | 解析重试 |
|---|---:|---|---:|---:|---:|---:|---:|
| medium | 0.00 | Qwen/Qwen3.8-27B | 0.783 | 0.995 | 42,956 | 0.000 | 0 |
| medium | 0.00 | deepseek-ai/DeepSeek-V3.2 | 0.900 | 0.990 | 38,597 | 0.000 | 0 |
| medium | 0.00 | deepseek-ai/DeepSeek-V4-Flash | 0.900 | 0.995 | 38,561 | 0.000 | 0 |
| medium | 0.15 | Qwen/Qwen3.8-27B | 0.833 | 0.990 | 42,956 | 0.000 | 0 |
| medium | 0.15 | deepseek-ai/DeepSeek-V3.2 | 0.833 | 0.990 | 38,594 | 0.000 | 0 |
| medium | 0.15 | deepseek-ai/DeepSeek-V4-Flash | 0.900 | 0.995 | 38,561 | 0.000 | 0 |
| medium | 0.30 | Qwen/Qwen3.8-27B | 0.933 | 0.995 | 42,956 | 0.000 | 0 |
| medium | 0.30 | deepseek-ai/DeepSeek-V3.2 | 0.933 | 0.990 | 38,579 | 0.000 | 0 |
| medium | 0.30 | deepseek-ai/DeepSeek-V4-Flash | 0.933 | 0.995 | 38,564 | 0.000 | 0 |
| medium | 0.45 | Qwen/Qwen3.8-27B | 0.733 | 0.990 | 42,956 | 0.000 | 0 |
| medium | 0.45 | deepseek-ai/DeepSeek-V3.2 | 0.867 | 0.990 | 38,588 | 0.000 | 0 |
| medium | 0.45 | deepseek-ai/DeepSeek-V4-Flash | 0.933 | 0.995 | 38,567 | 0.000 | 0 |
| medium | 0.60 | Qwen/Qwen3.8-27B | 0.933 | 0.995 | 42,988 | 0.000 | 0 |
| medium | 0.60 | deepseek-ai/DeepSeek-V3.2 | 0.867 | 0.995 | 38,582 | 0.000 | 0 |
| medium | 0.60 | deepseek-ai/DeepSeek-V4-Flash | 1.000 | 0.995 | 38,558 | 0.000 | 0 |
| small | 0.00 | Qwen/Qwen3.8-27B | 0.805 | 0.935 | 41,175 | 0.000 | 0 |
| small | 0.00 | deepseek-ai/DeepSeek-V3.2 | 0.657 | 0.930 | 37,927 | 0.000 | 0 |
| small | 0.00 | deepseek-ai/DeepSeek-V4-Flash | 0.748 | 0.925 | 37,864 | 0.000 | 0 |
| small | 0.15 | Qwen/Qwen3.8-27B | 0.805 | 0.935 | 41,175 | 0.000 | 0 |
| small | 0.15 | deepseek-ai/DeepSeek-V3.2 | 0.686 | 0.930 | 37,909 | 0.000 | 0 |
| small | 0.15 | deepseek-ai/DeepSeek-V4-Flash | 0.805 | 0.925 | 37,864 | 0.000 | 0 |
| small | 0.30 | Qwen/Qwen3.8-27B | 0.705 | 0.930 | 41,175 | 0.000 | 0 |
| small | 0.30 | deepseek-ai/DeepSeek-V3.2 | 0.581 | 0.930 | 37,903 | 0.000 | 0 |
| small | 0.30 | deepseek-ai/DeepSeek-V4-Flash | 0.681 | 0.920 | 37,852 | 0.000 | 0 |
| small | 0.45 | Qwen/Qwen3.8-27B | 0.867 | 0.940 | 41,172 | 0.000 | 0 |
| small | 0.45 | deepseek-ai/DeepSeek-V3.2 | 0.686 | 0.940 | 37,918 | 0.000 | 0 |
| small | 0.45 | deepseek-ai/DeepSeek-V4-Flash | 0.748 | 0.930 | 37,867 | 0.000 | 0 |
| small | 0.60 | Qwen/Qwen3.8-27B | 0.843 | 0.955 | 41,169 | 0.000 | 0 |
| small | 0.60 | deepseek-ai/DeepSeek-V3.2 | 0.805 | 0.935 | 37,894 | 0.000 | 0 |
| small | 0.60 | deepseek-ai/DeepSeek-V4-Flash | 0.805 | 0.940 | 37,867 | 0.000 | 0 |
