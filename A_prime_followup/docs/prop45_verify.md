# P3 核验：命题 4 / 命题 5

## A. 真实 T-Drive 上的 κ_eff（80 格，不一致 0）

| θ | 预算档位 | κ_eff | i*/k0 | 闭式@κ_eff | MILP@κ_eff | 下界增点不可行 |
|---:|---:|---:|---:|---|---|---|
| 0.0 | 0.7 | 0.750 | 9/12 | True | True | True |
| 0.0 | 1.0 | 1.000 | 12/12 | True | True | True |
| 0.3 | 0.7 | 0.583 | 7/12 | True | True | True |
| 0.3 | 1.0 | 1.000 | 12/12 | True | True | True |
| 0.6 | 0.7 | 0.500 | 6/12 | True | True | True |
| 0.6 | 1.0 | 0.750 | 9/12 | True | True | True |
| 0.9 | 0.7 | 0.167 | 2/12 | True | True | True |
| 0.9 | 1.0 | 0.333 | 4/12 | True | True | True |
| 0.0 | 0.7 | 0.667 | 8/12 | True | True | True |
| 0.0 | 1.0 | 1.000 | 12/12 | True | True | True |
| 0.3 | 0.7 | 0.667 | 8/12 | True | True | True |
| 0.3 | 1.0 | 1.000 | 12/12 | True | True | True |
| 0.6 | 0.7 | 0.833 | 10/12 | True | True | True |
| 0.6 | 1.0 | 1.000 | 12/12 | True | True | True |
| 0.9 | 0.7 | 0.083 | 1/12 | True | True | True |
| 0.9 | 1.0 | 0.167 | 2/12 | True | True | True |
| 0.0 | 0.7 | 0.667 | 8/12 | True | True | True |
| 0.0 | 1.0 | 1.000 | 12/12 | True | True | True |
| 0.3 | 0.7 | 0.583 | 7/12 | True | True | True |
| 0.3 | 1.0 | 1.000 | 12/12 | True | True | True |
| 0.6 | 0.7 | 0.667 | 8/12 | True | True | True |
| 0.6 | 1.0 | 0.917 | 11/12 | True | True | True |
| 0.9 | 0.7 | 0.167 | 2/12 | True | True | True |
| 0.9 | 1.0 | 0.417 | 5/12 | True | True | True |

## B. 小实例：两阶段贪心的完备性与覆盖

* 完备性违反（`diagnose` 可行但 QG 未满足硬下界）：**0**
* QG/OPT_L 覆盖比：min = 0.8889，mean = 0.9815

命题 4 只承诺完备性（可行 ⇒ 硬下界必达），不承诺常数覆盖比；上表 min 越低，说明「强制配额挤掉覆盖」越明显，正好量化了公平—覆盖的取舍。
