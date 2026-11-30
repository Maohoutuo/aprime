# 实验存档说明（archive-v1）

本文件锁定"理论扩展前"的实验状态。目的：后续做帕雷托最小松弛、多资源
$\kappa_{\mathrm{eff}}$、动态增量诊断等新实验时，**任何回滚都能恢复到此处**，
且不必重新猜测每个结果文件的口径、参数与结论方向。

---

## 1. 存档点

| 项 | 值 |
|---|---|
| 仓库 | `D:\composition`（本地，未推送远端） |
| 分支 | `cursor/course-paper-aprime-1d60` |
| Tag | `archive-v1` |
| 提交（含本文档） | 见 `git log --oneline -1 archive-v1` |
| 状态 | 工作区干净 |
| 测试门禁 | **158 passed** |

存档前的 6 个提交：

```
db9b5dd  feat(scale): 合成规模压力实验至 5000 人与论文口径收紧
183b80a  feat(baseline): 文献公平排序基线（Celis 风格 + 比例轮转）
2fb4637  docs(paper): 论文纳入 LLM 三模型小节与贡献第 7 点
9ff218f  results: 三模型 30-seed no-pad 结果与合成偏好 DGP
0a2f55b  feat: LLM 重试/no-pad、聚类统计与配套测试
100960e  chore(gitignore): 把 A_prime_followup 纳入版本控制
```

**回滚方法**（新实验失败时）：

```powershell
# 只看不改
git log --oneline archive-v1

# 丢弃全部未提交改动，回到存档点
git reset --hard archive-v1

# 保留新实验改动，但把当前分支指回存档点
git reset --soft archive-v1

# 想在新分支上试错，不污染存档
git checkout -b exp/theory-v2 archive-v1
```

---

## 2. 实验结果总览（按类别）

路径约定：`A/results/` = `A_prime_followup/results/`，`a/results/` = `aprime/results/`。

### A. 理论核验类

| 实验 | 脚本 | 结果 | 规模 | 结论方向 |
|---|---|---|---|---|
| 命题 4/5 核验 | `run_prop45_verify.py` | `A/results/prop45_verify.{json,md}` | T-Drive 80 格 + 40 小例 | 正面：闭式判定与 MILP 0 不一致；QG/精确覆盖比最小 0.89、均值 0.98 |
| 界紧性 | `run_baselines.py` 相关 | `A/results/bound_tightness.{json,md}` | 构造实例 | 中性：界的松紧实证 |
| 贪心界审计 | `run_greedy_bound_audit.py` | `A/results/greedy_bound_audit.{json,md}` | 构造反例 | **负面（诚实）**：步数口径简单密度贪心无常数保证，比值可任意趋 0 |
| 约束语义审计 | `audit_constraint_semantics.py` | `A/results/constraint_semantics_audit.{json,md}` | — | 中性：语义边界核对 |

### B. 可行性诊断

| 实验 | 脚本 | 结果 | 规模 | 结论方向 |
|---|---|---|---|---|
| 诊断验证（任务二） | `run_feasibility_diagnostics.py` | `A/results/feasibility_diagnostics.{json,md}` | **302 实例**（154 可行） | 正面：枚举/MILP/证书三类核验均 **0 不一致**；48 个较大实例平均 0.010 s |
| GQC 四象限 + $\kappa_{\mathrm{eff}}$ | `run_gqc_diagnosis.py` | `A/results/gqc_diagnosis.{json,md}` | 200 合成实例（5–12 人） | 正面：四象限 100% 正常；$\kappa_{\mathrm{eff}}$ 桶 24/167/9 |
| 多资源预算耦合 | `run_coupled_budget.py` | `A/results/coupled_budget.{json,md}` | 90 实例（2/3/4 区域） | **负面但重要**：折成单预算会误判 **10/90 = 11.1%** |
| 真实 T-Drive 复核 | `run_real_feasibility.py` | `A/results/real_tdrive_feasibility.{json,md}` | 40 格 | 正面：ok=40，算法失败 0；$\kappa$ 被预算压缩 28/40 |

### C. 真实规模与规模压力

| 实验 | 脚本 | 结果 | 规模 | 结论方向 |
|---|---|---|---|---|
| P5 真实规模 | `run_real_scale.py` | `A/results/real_scale_feasibility.{json,md}` | T-Drive **60/120/240/480 人** | 正面：480 人诊断均值 0.119 s、最大 0.216 s |
| GeoLife 跨数据集 | 同上 `--dataset geolife` | `A/results/real_scale_feasibility_geolife.{json,md}` | 60–480 人 | 正面：结论与 T-Drive 一致 |
| Porto 跨数据集 | 同上 `--dataset porto` | `A/results/real_scale_feasibility_porto.{json,md}` | 60–240 人 | 正面（OD-only 口径）：72 格中 71 格 ≤0.014 s，**1 格离群 4.75 s** |
| Porto 可行性 | `run_real_feasibility.py` | `A/results/real_porto_feasibility.{json,md}` | — | 正面 |
| **规模压力（合成）** | `run_scale_stress.py` | `A/results/scale_stress.{json,md}` | **1000/2000/5000 人，各 3 实例** | **负面（诚实）**：诊断 0.90→1.44→**8.77 s**（约 $O(n^{1.9})$）；构建 80→165→468 s 才是瓶颈；内存 172→468→**2209 MB** |
| **重叠近似（合成）** | `run_overlap_approx.py` | `A/results/overlap_approx.{json,md}` | **1250 实例，n=10–20，g=3–6** | **正面但非常数**：贪心对可行实例失败 0 次；经验比均值 1.043、最大 1.667（相对 MILP 精确 OPT）；对数保证 `1+ln Q`，不是常数；max-group 下界最差 5.0，偏松 |
| **重叠固定预算边界（合成）** | `run_overlap_budget_boundary.py` | `A/results/overlap_budget_boundary.{json,md}` | **3 组配置，合计 950 实例** | **关键边界**：预算设为 exact OPT 时贪心假阴性率 17.7%/36.0%/43.5%；对数界违反 0；贪心不是预算内可行性完备判定器 |
| **端到端固定预算：贪心 vs LP 舍入** | `run_overlap_endtoend.py` | `A/results/overlap_endtoend.{json,md}` | **合成 300 例（n=14, Q=5, p=0.5）+ T-Drive 15 例** | **合成**：贪心假阴性率 25.67%、LP 舍入 9.33%；成本/OPT 均值贪心 1.07 vs LP 舍入 1.08。**预算紧时 LP 舍入假阴性显著更低，但未归零，仍不能替代 MILP**。真实 T-Drive 例四法均达 OPT，无区分度 |
| **公平—覆盖—可行取舍（重叠分组）** | `run_fairness_lp_rounding.py` | `A/results/fairness_lp_rounding.{json,md}` | **T-Drive 60 人，θ=0.3/0.6，各 8 实例** | **LP 舍入 + 贪心填充**：覆盖 25.1（纯贪心 28.6）、弱下界满足率 100%、空组 0、gqc_gap 0.124（纯贪心 0.182）；纯 LP 弱覆盖覆盖仅 8.1，硬配额空组 0.75。结论：LP 做种子再贪心填充，可在不牺牲覆盖的前提下提升公平性 |
| **Pareto 主图 + LP 种子** | `run_pareto_lp.py` | `A/results/pareto_lp_seed_tdrive.{json,md,png}` | **T-Drive 8 实例 × θ=0/0.45/0.9 × κ=0.5/0.75/1.0 × tier=1.0/1.5** | **低 θ**：LP 覆盖略低于 A′/GQC（弱下界约束）、弱下界 100%、空组 0；**高 θ=0.9**：QG 硬配额 coverage 归零，LP 仍保持弱下界 100% 且覆盖 13.3（接近 A′/GQC 的 14.1）。弱下界比硬配额更能容忍预算紧张，但约束不等价，不能直接横向宣称更优 |
| **重叠近似（真实轨迹）** | `run_overlap_real.py` | `A/results/overlap_real.{json,md}` | **T-Drive 10 格（θ=0.3/0.6，各 5）** | 假阴性率 0.0；greedy/OPT 均值 1.0；真实轨迹但偏好合成，capability×空间半区重叠标签 |
| **对数界紧性搜索** | `run_overlap_tightness_search.py` | `A/results/overlap_tightness_search.{json,md}` | **6 个 Q，各 1000 搜索实例** | **未找到紧例**：ratio 1.50–1.67，未随 Q 增长；不构成更强上界或紧性结论 |
| **有界重叠 HΔ 常数近似** | `run_overlap_bounded_delta.py` | `A/results/overlap_bounded_delta_{singleton,nosingleton}.md` | **Δ=1–8，各 200 实例，Q=12** | **受限常数界**：每位参与者≤Δ 个群体、每组下界 1 时贪心不超 HΔ·OPT，HΔ 违反 0；LP 阈值 τ=1/Δ 实际出现漏覆盖（Δ=3 时 1/200），不保证可行性恢复 |
| **LP 舍入条件性常数近似** | `run_overlap_lp_rounding.py` | `A/results/overlap_lp_rounding*.md` | **Δ=2/3/4/6/8，各 120 实例** | **可证明**：频率舍入 τ=1/Γ 全覆盖且≤Γ·LP*（未覆盖恒 0、保证违反 0，比值均值 1.01–1.56）；双向有界（Γ≤Δ，后为特例）和仅大小界（修补后≤2Δ·LP*，保证违反 0）均验证通过；全部 600 实例均满足 Γ>Δ，说明 Γ≤Δ 并非覆盖必要条件，比值远低于界，不说明紧 |
| **LP 舍入常数紧性** | `run_overlap_tightness_constants.py` | `A/results/overlap_tightness_constants.{json,md}` | **all-but-one k=3–12、三角形族 m=4–8、网格 k=2–4，+300 随机探针** | **界 1 可达**：all-but-one 族精确取等 cost=Γ·LP*（全部 1.0，LP 最优解唯一故与求解器无关）；**界 3 不紧**：2Δ·LP* 探针最大仅 1/3、该族恰 1/2 |
| **条件性界真实数据校验** | `run_overlap_bound_real.py` | `A/results/overlap_bound_real.{json,md}` | **T-Drive 60 人，θ=0.3/0.6/0.9，各 5 实例，共 15** | **0 次违规**：Δ=2、Γ=24–60（全部 Γ>Δ，双向条件不成立），频率舍入仍全覆盖；三个界及 H_Δ 贪心均未被超越；经验比值均为 1.0（实例简单，不代表界紧，仅证立假设未被真实结构破坏） |

### D. 公平性与配额

| 实验 | 脚本 | 结果 | 规模 | 结论方向 |
|---|---|---|---|---|
| 公平口径对照 | `run_fairness_baselines.py` | `A/results/fairness_baselines.{json,md}` | **240 格** | 正面：`exclusion_gap` 能力份额 0.230 vs 人数份额 0.082（$p=7.6\times10^{-18}$） |
| 公平稳健性 | `run_fairness_sensitivity.py` | `A/results/fairness_sensitivity_tdrive.{json,md}` | **256 格** | **条件性**：主张成立率仅 **0.746**，最弱分档 0.531 |
| 群体数敏感性 | `run_group_count_sensitivity.py` | `A/results/group_count_sensitivity_tdrive.{json,md}` | **192 格**（2/3/4 档） | **负面（诚实）**：双重占优成立率 0.484/0.531/0.500，**不随分档收敛** |
| 文献公平排序基线 | `run_lit_baselines.py` | `A/results/lit_baselines.{json,md}` | **40 格** | **双向（见下）** |

**文献基线（40 格，κ=0.8，θ∈{0,0.3,0.6,0.9}，small+medium，5 seeds）关键数字：**

| 方法 | 覆盖 | gqc_gap | cfi_gap | exclusion_gap | floor_ok | 可行率 |
|---|---:|---:|---:|---:|---:|---:|
| A′ | 39.775 | 0.0566 | 0.1500 | −0.0583 | 0.450 | 1.000 |
| **GQC** | **40.550** | **0.0503** | 0.1477 | −0.0583 | 0.450 | 1.000 |
| MSCTA | 41.500 | 0.0943 | 0.1799 | −0.1313 | 0.325 | **0.275** |
| CAF-TCA | **42.800** | 0.0690 | 0.1421 | **−0.0021** | 0.400 | 0.525 |
| 比例轮转 | 38.925 | 0.0516 | 0.1494 | +0.0063 | 0.475 | 1.000 |
| 公平配额贪心 | 39.050 | 0.0526 | 0.1495 | +0.0292 | 0.475 | 1.000 |

- **对我方有利**：GQC 在「覆盖 + `gqc_gap`」联合上优于两个公平排序基线；MSCTA 可行率仅 0.275、CAF-TCA 硬下界达标率仅 0.400。
- **对我方不利**：公平排序基线的 `exclusion_gap` 明显更好（+0.0063/+0.0292 vs −0.0583）；CAF-TCA 覆盖最高且 `exclusion_gap` 最接近 0。
- **综合**：无任何方法全维占优——正好支撑"覆盖/公平/可行性不能单一排名替代"。

### E. 权衡曲线与恢复策略

| 实验 | 脚本 | 结果 | 规模 |
|---|---|---|---|
| 主 Pareto（配额） | `run_pareto_quota.py` | `A/results/pareto_quota_tdrive.{json,md,png}` | T-Drive 200 格 |
| $\kappa$ × 松弛 | `run_pareto_kappa_slack.py` | `A/results/pareto_kappa_slack.{json,md,png}` | — |
| 小规模 Pareto | `run_pareto_real.py` | `A/results/pareto_tdrive_small.{json,md}` | small |
| 预算扫描 | `run_budget_sweep.py` | `A/results/budget_sweep_tdrive.{json,md}` | — |
| $\theta$ 曲线 | `run_baselines.py` | `A/results/theta_curve_tdrive_small_n3.{json,md}` | small, n=3 |
| 恢复策略 | `run_recovery_strategies.py` | `A/results/recovery_strategies_tdrive.{json,md}` | T-Drive |
| 方法基线对照 | `run_baselines.py` | `A/results/baselines_compare.{json,md}` | P108/P109 |
| 候选池 × 网格 | `run_k_grid_sweep.py` | `A/results/k_grid_sweep.{json,md}` | $k$∈{6,12,24} × small/medium/large |

### F. 合成偏好 DGP

| 实验 | 脚本 | 结果 | 规模 | 结论 |
|---|---|---|---|---|
| $\varphi$ 代理量恢复 | `gen_pref_population.py` | `a/results/pref_dgp/pref_dgp_small20_recover.{json,md}`、`recover_n200/` | n=20、n=200 | 参数可恢复（n=200 单次通过） |
| 下游稳定性 | 同上 | `a/results/pref_dgp/downstream_small20/` | n=20 | 下游指标稳定 |

**口径**：偏好**恒为合成**，无任何真实偏好调查数据。这些结果只支撑"DGP 下结论稳"，不构成真实人群证据。

### G. LLM 候选生成（最终口径）

| 实验 | 脚本 | 结果 | 规模 |
|---|---|---|---|
| **三模型 no-pad（最终）** | `run_three_model_sweep.py` → `analyze_three_model.py` | `a/results/llm_three_model_nopad/` | **30 seeds × 20 人 × 30 格** |
| 早期 5-seed 补齐口径 | 同上 | `a/results/llm_three_model/` | 5 seeds（**仅作对照，不作结论**） |
| 补齐污染版（已归档） | 同上 | `a/results/llm_three_model_v1_padding_confounded/` | **禁止引用** |

**最终结果（聚类 + Holm + TOST）：**

| 模型 | 命中率 | 近似比 | 选不满率 | 平均返回条数 |
|---|---:|---:|---:|---:|
| DeepSeek-V4-Flash | 0.8220 | 0.9627 | 38.78% | 2.954 |
| DeepSeek-V3.2 | 0.7677 | 0.9562 | 36.05% | 2.671 |
| Qwen3.8-27B | 0.7984 | 0.9609 | 25.92% | 2.965 |

| 对比 | 均值差 | Holm $p$ | TOST(±0.05) | 判定 |
|---|---:|---:|---:|---|
| V4 − V3.2 | +0.0582 | **0.0016** | 0.706 | 显著更优 |
| V4 − Qwen | +0.0072 | 0.663 | **0.007** | ±5pp 内等价 |
| V3.2 − Qwen | −0.0578 | **0.0194** | 0.644 | 显著更差 |

**结论：V4-Flash ≈ Qwen > V3.2。** 重试路径在真实负载下已被触发（`failure_rate>0` 的格 15/30，解析重试累计 9570 次）。

---

## 3. 必须保留的负面结论 / 口径限制

这些是论文的诚实边界，**新实验不得悄悄推翻**，若推翻需给出新证据：

1. **偏好恒为合成**，无真实偏好调查；LLM 与 DGP 结论只限于合成 DGP。
2. **伪重复教训**：早期把 100 个（scale×θ×seed）观测当独立样本得到 $p=0.00068$，按 seed 聚类后失效；**正确单位是 seed**。
3. **补齐混淆**：fallback 按满意度降序填充会把 OPT 路线顺带塞入，虚高命中率；最终口径为 `--no-pad`。
4. **诊断不是全规模毫秒级**：480 人 0.119 s（毫秒级），5000 人 8.77 s（秒级，约 $O(n^{1.9})$）。
5. **端到端瓶颈在候选构建**，不在诊断：构建 80→468 s。
6. **GQC 不全面占优**：`exclusion_gap` 上不如公平排序基线；CAF-TCA 覆盖更高。
7. **群体数不收敛**：双重占优成立率 0.484/0.531/0.500。
8. **公平主张仅条件成立**：256 格中成立率 0.746，最弱分档 0.531。
9. **Porto 为 OD-only**，不能写成轨迹级复现；存在 1 格 MILP 离群 4.75 s。
10. **`adaptive` 分组未触发切换**（与 `value` 逐位相同），不构成独立证据。
11. **规模压力实验是合成数据**，不外推真实可行率；其"可行率 1.00"是档位 1.0 的构造结果，非规模效应。

---

## 4. 复现命令

```powershell
cd D:\composition

# 测试门禁（179 项）
py -3.14 -m pytest aprime\tests -q

# 理论核验
py -3.14 A_prime_followup\experiments\run_prop45_verify.py
py -3.14 A_prime_followup\experiments\run_greedy_bound_audit.py

# 可行性诊断
py -3.14 A_prime_followup\experiments\run_feasibility_diagnostics.py
py -3.14 A_prime_followup\experiments\run_gqc_diagnosis.py
py -3.14 A_prime_followup\experiments\run_coupled_budget.py

# 真实规模（60/120/240/480）
py -3.14 A_prime_followup\experiments\run_real_scale.py --workers 60,120,240,480 --instances 2

# 规模压力（合成 1000/2000/5000，约 35 分钟）
py -3.14 A_prime_followup\experiments\run_scale_stress.py --workers 1000,2000,5000 --instances 3

# 公平与文献基线
py -3.14 A_prime_followup\experiments\run_fairness_baselines.py
py -3.14 A_prime_followup\experiments\run_lit_baselines.py

# 合成偏好 DGP
py -3.14 aprime\experiments\gen_pref_population.py

# LLM 三模型（30 seeds，约 80 分钟；种子 0–9 命中缓存）
py -3.14 A_prime_followup\experiments\run_three_model_sweep.py
py -3.14 A_prime_followup\experiments\analyze_three_model.py
```

LLM 相关需要 `.env` 里的 `SILICONFLOW_API_KEY`；模板见 `agentsense/.env.example`（不含真实 key）。

---

## 5. 后续实验计划（理论扩展方向）

按"性价比"排序，均属在原框架内扩展，不重建数学体系：

| 优先级 | 方向 | 目标产物 | 状态 |
|---|---|---|---|
| 1 | **帕雷托最小松弛证书** | `results/pareto_relaxation.{json,md}` + `results/pareto_relaxation_4d.{json,md}` + 命题 | **已完成（archive-v2 + 4 维扩展 archive-v20）** |
| 2 | **多资源预算下的 $\kappa_{\mathrm{eff}}$** | `results/multi_resource_kappa.{json,md}` + `results/multi_resource_kappa_scale.{json,md}` | **已完成（archive-v3 + 规模/资源维度扩展 archive-v18）** |
| 3 | **动态增量诊断** | `results/incremental_diagnosis.{json,md}` + `results/incremental_diagnosis_scale.{json,md}` | **已完成（archive-v4 + 规模/序列扩展 archive-v19）** |
| 4 | 重叠结构近似算法 | `results/overlap_approx.{json,md}` + 对数保证 + 有界重叠 HΔ 常数界 | **已完成（archive-v8）** |

### 方向 A 的边界与更难尝试（archive-v16）

`results/overlap_approx.{json,md}` 中的基础结论仍有效：`f(S)=Σ_g min(L_g,|S∩g|)` 单调子模，标准贪心给出 `(1+ln Q)·OPT` 对数界；它不自动提供固定预算下的完备判定。

**固定预算结果** `results/overlap_budget_boundary.{json,md}`：预算设为 exact OPT，三组共 950 例，贪心假阴性率 **17.7% / 36.0% / 43.5%**；对数界违反 0 次。结论：exact/MILP 仍需负责可行性，贪心只负责构造近似方案。

**真实轨迹结果** `results/overlap_real.{json,md}`：T-Drive 真实轨迹、合成偏好，capability × 空间半区重叠标签，10 格中假阴性 0，greedy/OPT=1.0。仅为该轨迹和几何分组的结果，不能外推真实公平性。

**对数界紧性搜索（扩展）** `results/overlap_tightness_search2.{json,md}`：Q=4/6/8/10/12/16/20/24/30，各 200 个 random weighted-set-cover 实例（每人属于多个群体，集合大小不等，成本 1–12，含单元素集合），每个实例用 MILP 求 exact OPT。最好 greedy/OPT：Q=4 时 **1.600**，随后下降，Q=30 时 **1.429**；平均比值 1.047–1.092，**不随 Q 增长**，与 `1+ln Q` 差距巨大（Q=30 时差距 2.97）。手工构造的确定性紧例（分层嵌套）早期尝试均产生比值恒为 1 的退化实例，故未采用。结论：在当前结构/搜索范围内**未观察到对数紧性**，这是**搜索失败/边界证据**，不证明结构拥有更强上界，也不支持紧性主张。

**有界重叠 HΔ 常数界** `results/overlap_bounded_delta_*.md`：L_g=1、每位参与者≤Δ 个群体、单预算，Δ=1/2/3/4/6/8 各 200 实例，Q=12。贪心在所有实例中 cost ≤ H_Δ·OPT（HΔ 违反 0）；但 HΔ 经验值远低（比值均值约 1.00–1.09），实例偏容易，**不说明界紧**。LP 阈值舍入 τ=1/Δ 实际出现漏覆盖（无单体集合构造下，Δ=3 时 1/200），直接说明该舍入不能单独恢复可行解。

**LP 舍入条件性常数近似** `results/overlap_lp_rounding*.md`：在 `L_g=1`、单预算、每人一条路线下，记 Δ=max 集合大小、Γ=max 群体度、LP* 为覆盖 LP 最优值。

* **定理 C（频率舍入，无耦合条件）**：τ=1/Γ 阈值舍入**覆盖全部群体**，成本 ≤ Γ·LP* ≤ Γ·OPT。证明：若某组未覆盖，则覆盖它的所有 u 满足 x_u<1/Γ，故 Σx_u < deg(g)/Γ ≤ 1，与 LP 约束矛盾。成本：被选中的 u 有 c_u ≤ Γ·c_u·x_u。
* **定理 A（Γ ≤ Δ 特例）**：取 τ=1/Δ 的阈值舍入亦全覆盖，成本 ≤ Δ·LP* ≤ Δ·OPT。证明同上，未覆盖则 Σx_u < deg(g)/Δ ≤ Γ/Δ ≤ 1。
* **定理 B（仅有 Δ 界）**：阈值舍入 + 每个未覆盖组补最便宜覆盖者，成本 ≤ 2Δ·LP* ≤ 2Δ·OPT。证明：c_{u*} ≤ Σ_{u∋g} c_u x_u 且每个 u 至多被 |G_u| ≤ Δ 个未覆盖组计入。

三者取小可得 `min(Γ, 2Δ)·LP*` 的可构造上界。

**紧性（results/overlap_tightness_constants.md）**：
* 界 1（Γ·LP*）**可达**：all-but-one 族（k 集合 × k 群体，S_j 覆盖除 g_j 外全部）中，LP 最优解唯一且对称，频率舍入精确取等 cost = Γ·LP*（k=3/4/5/6/8/10/12 全部 =1.0），OPT=2。这是与求解器无关的紧性证据，但**相对 LP*** 的常数界，不是相对 OPT 的紧性（成本/OPT=k/2，另议）。
* 界 3（2Δ·LP*）**不紧**：随机探针（300 例）中修补成本/(2Δ·LP*) 最大 1/3；all-but-one 族恰为 1/2。故 2Δ 是粗界，实际取 min(Γ, 2Δ)。
* 注意：频率舍入的实际成本依赖求解器返回哪个最优 LP 解（族 B/C 有多个最优解），只能断言“界可达”，不能断言“实现必然取等”。

实验：Δ=2/3/4/6/8 各 120 实例（另加频率模式 120×5），频率构造**未覆盖恒 0、保证违反 0，比值均值 1.01–1.56**；且全部 600 个实例均满足 **Γ>Δ**（双向有界条件不成立），证明 Γ≤Δ 并非阈值舍入覆盖的必要条件。仅大小界构造修补后全覆盖、保证违反 0。比值远低于理论上界，**不说明界紧**。

**诚实边界**：得到的是条件性常数界（需 L_g=1、单预算、每人一条路线）和对数界，不是无条件常数近似；上界（`upper`）与多资源预算明确不支持（抛 `ValueError`）；固定预算下贪心可有假阴性，不能替代 exact/MILP 判定。频率界 Γ 与 2Δ 都随实例结构变化，没有一个是与结构无关的绝对常数；"可达"只指存在取等的最优 LP 解，不代表实现必然达到。

**方向 B：多资源预算 κ_eff 规模与资源维度扩展（archive-v18）**

`results/multi_resource_kappa_scale.{json,md}`：参与者规模 24/48，资源数 2/4/8/12/16，档位 tier=1.0，θ=0.3/0.6/0.9，每格 2 实例。对比多资源精确 κ_eff（`diagnose()` MILP 判定，各资源独立容量）与折成单一总预算的单资源 κ_eff（closed_form 闭式判定）。

* **折损随资源数单调增大**：W=24 时折损均值 R=2:0.00 → R=4:0.06-0.07 → R=8:0.10-0.17 → R=12:0.23-0.30 → R=16:0.34-0.37；W=48 时趋势一致（R=16 时折损达 0.34-0.46）。说明把多资源折成单一总预算会高估可承受比例下界，且高估程度随独立资源数增加而显著。
* **趋势对规模不敏感**：W=24 与 W=48 两档折损曲线形状一致，结论对参与者数量不敏感。
* **多资源 κ_eff 在资源数较多时趋于饱和**（W=24: R=8/12/16 的 κ_multi 基本不变），说明瓶颈不再是资源数本身，而是联合约束下的结构性不可行。
* 该结论与 P107 单预算误判 11.1% 互为印证：多资源耦合瓶颈是折预算高估可行性的核心原因。

**方向 C：动态增量诊断规模与序列长度扩展（archive-v19）**

`results/incremental_diagnosis_scale.{json,md}`：起始规模 n0=60/120，序列长度 m_add=40/80（每步加入 1 人），θ=0.3/0.6，2 seeds，共 16 组。对比全量重算 vs 增量维护的可行性判定与 κ_eff 二分耗时及判定一致性。

* **判定严格一致**：全部 16 组可行性一致率 / κ_eff 一致率 = 100%，增量口径与全量 closed_form_feasible 判定结果完全等价。
* **加速比随规模提升**：可行性判定加速比 n0=60 时 34-41×，n0=120 时 47-59×；κ_eff 二分加速比 n0=60 时 36-88×，n0=120 时 37-90×。
* **增量耗时对规模不敏感**：全量可行性耗时随规模增大（约 0.00027s → 0.00052s），增量耗时几乎恒定（~0.00001s），说明增量口径在更大规模下优势更明显，适合动态流式场景。

**方向 E：帕雷托最小松弛证书 4 维扩展（archive-v20）**

`results/pareto_relaxation_4d.{json,md}`：在 3 维（预算 / 阈值 / 下界）基础上加入第 4 维**参与者池扩大倍数**（固定原预算与原下界，只增加参与者数量），对 A_budget_bound / B_headcount_bound 两类不可行实例求最小松弛倍数。

* **第 4 维在此构造下无区分度**：全部 12 个实例的参与者池倍数均为 unfixable（放大到 8 倍仍不可行）。逐步诊断发现：B_headcount_bound 中扩大参与者池能满足 headcount，但最便宜 L 人的成本之和仍超预算（infeasible:budget），说明该构造下扩大参与者池无法单独修复不可行，预算瓶颈更刚性。
* **3 维结论不变**：A_budget_bound 预算可修（1.67）、下界可修（1.50–1.62），阈值不可修；B_headcount_bound 仅下界可修（1.33–1.50），预算与阈值均不可修。
* 诚实发现：不可行性诊断若只报“是/否”而不报原因，决策者可能误以为"招募更多人"能修，实际该构造下预算是核心瓶颈，需联合放宽预算+减名额。

### 方向 B：对数界 (1+ln Q) 紧性（archive-v16）

`results/overlap_tightness_search2.{json,md}`：Q=4/6/8/10/12/16/20/24/30，各 200 个 random weighted-set-cover 实例（每人属于多个群体，集合大小不等，成本 1–12，含单元素集合），每个实例用 MILP 求 exact OPT。最好 greedy/OPT：Q=4 时 **1.600**，随后下降，Q=30 时 **1.429**；平均比值 1.047–1.092，**不随 Q 增长**，与 `1+ln Q` 差距巨大（Q=30 时差距 2.97）。手工构造的确定性紧例（分层嵌套）早期尝试均产生比值恒为 1 的退化实例，故未采用。结论：在当前结构/搜索范围内**未观察到对数紧性**，这是**搜索失败/边界证据**，不证明结构拥有更强上界，也不支持紧性主张。下一步若继续，应转向证明该特殊结构比一般子模集合覆盖更强，而不是继续把随机搜索结果写成常数近似。

**新实验的硬性要求**（从现在起适用）：

1. 新结果一律写进 **新文件名**，不得覆盖上表已有文件；
2. 每个新结果必须带 `provenance` 块与"合成/真实"标注；
3. 统计检验一律按 **seed 聚类** + 多重比较校正；
4. 若结论与第 3 节冲突，必须在结果 md 与论文中**同时**说明，不得只改一边；
5. 新脚本建议先在新分支试跑：`git checkout -b exp/theory-v2 archive-v1`。
