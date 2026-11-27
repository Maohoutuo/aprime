# A′ Follow-up：可行性优先的公平个性化选择（任务一/二实验包）

本目录是 A′ 之后新论文的实验工作区，**不改动** `aprime/` 下的原有代码与结果。
当前覆盖研究计划中的任务一（可行性理论）与任务二（诊断、冲突定位、最小松弛）。

## 目录

```
A_prime_followup/
├── experiments/
│   ├── run_bound_tightness → (在 aprime/experiments 内) 界紧性检验，输出到本目录 results/
│   ├── run_feasibility_diagnostics.py   可行性判定 / 冲突归因 / 最小松弛，三重对照验证
│   ├── run_feasibility_theory.py        三条命题的文档生成 + 机器核验（划分闭式判定、重叠反例）
│   ├── run_gqc_diagnosis.py             GQC 承诺 × 问题可行性的四象限统计
│   ├── run_coupled_budget.py            多资源（分区）预算下"折成单一总量"的漏判率（用主库 MultiResourceBudget）
│   ├── run_real_feasibility.py          P1：真实 T-Drive 上的可行性 / GQC 四象限 / 配额压缩
│   ├── run_pareto_quota.py              P2：公平—覆盖—可行率 Pareto（A′ / GQC / QG 对照）
│   ├── run_pareto_real.py               真实 T-Drive：覆盖—满意度—可行率数据
│   └── run_prop45_verify.py             P3：命题 4（两阶段贪心完备性）与命题 5（κ_eff）核验
│   ├── run_baselines.py                 方法基线对照（A′ vs 普通/成本/随机/迭代/SA/GQC/exact + Wilcoxon+Holm）
│   ├── run_fairness_baselines.py        公平口径对照（人数份额 vs 能力份额 vs Least-Selected；exclusion_gap）
│   ├── run_pareto_kappa_slack.py        κ×slack Pareto（覆盖—偏差—排除差；GQC 两旋钮）
│   ├── run_k_grid_sweep.py              候选池大小 × 网格规模（P106/P107）
│   ├── audit_constraint_semantics.py    约束语义独立审计（S1–S4 + 阳性对照，A-1）
│   ├── run_greedy_bound_audit.py        A′ 覆盖保证核验（拟阵 1/2 vs 背包无界，B-1）
├── docs/
│   ├── feasibility_theory.md            命题 1–5 + 证明 + 最小反例 + 实验对应
│   ├── prop45_verify.md                 P3 核验报告（κ_eff 精确性 + 两阶段完备性）
│   ├── constraint_semantics_audit.md    P0 约束语义独立审计（S1–S4 + 签字清单）
│   ├── theory_audit.md                  P0 A′ 覆盖保证核验（1/2 vs 背包无界 + 修正意见）
│   ├── references_verified.md           P0 引文 DOI 核对记录（Crossref/OpenAlex）
│   └── data_alternatives_for_grab.md    Grab-Posisi 替代数据结论（Porto/GeoLife 分层替代）
├── paper/
│   ├── section0_abstract_contributions.md   摘要 / 贡献点 / 与 A′ 差异（论文写作材料）
│   ├── section4_feasibility.md              第 4 节草稿：可行性分析（五条命题）
│   ├── section5_experiments.md              第 5 节草稿：实验设计与结果（含 GeoLife 跨数据集对照）
│   ├── latex/
│   │   ├── main.tex                         LaTeX 提交稿总入口（xelatex 编译）
│   │   ├── sec_intro.tex                    第 1 节：引言与贡献
│   │   ├── sec_feasibility.tex              第 2 节：五条命题与机器核验
│   │   ├── sec_experiments.tex              第 3 节：实验（含 GeoLife 跨数据集对照）
│   │   ├── appendix.tex                     附录 A：大规模诊断完整结果（脚本生成）
│   │   └── README.md                        LaTeX 编译说明
│   ├── build_appendix.py                    从 results json 生成 LaTeX 附录表
│   ├── build_docx.py                        Word 提交稿生成脚本（python-docx）
│   └── submission.docx                      Word 提交稿（含表格/Pareto 主图/附录）
└── results/
    ├── bound_tightness.{json,md}
    ├── feasibility_diagnostics.{json,md}
    ├── feasibility_theory.json
    ├── gqc_diagnosis.{json,md}
    ├── coupled_budget.{json,md}
    ├── pareto_tdrive_small.{json,md}
    ├── real_tdrive_feasibility.{json,md}
    ├── pareto_quota_tdrive.{json,md,png}   ← P2 Pareto 主图数据与图
    ├── prop45_verify.{json,md}              ← P3 核验结果（κ_eff + 两阶段完备性）
    ├── real_scale_feasibility.{json,md}     ← P5 大规模真实数据（480 人 T-Drive）可行性诊断
    ├── real_scale_feasibility_geolife.{json,md} ← GeoLife 跨数据集验证（480 人）
    ├── baselines_compare.{json,md}          ← 方法基线对照（P108/P109 + §7-H 统计口径）
    ├── fairness_baselines.{json,md}         ← 公平口径对照（P111/P112/P113/P117）
    ├── pareto_kappa_slack.{json,md,png}     ← κ×slack 覆盖—偏差—排除差 Pareto（P115）
    ├── k_grid_sweep.{json,md}               ← 候选池大小×网格规模（P106/P107）
    ├── constraint_semantics_audit.{json,md} ← 约束语义独立审计（S1–S4 + 阳性对照）
    ├── greedy_bound_audit.{json,md}         ← A′ 覆盖保证核验（1/2 vs 背包无界 + 反例）
    ├── real_tdrive_feasibility.{json,md}    ← P1 真实 T-Drive 四象限与 κ 压缩（本轮重跑，40 格）
    └── theta_curve_tdrive_small_n3.{json,md}
```
```

## 复现命令

```powershell
# 界紧性（原 A′ 脚本，输出到本目录）
py -3.14 aprime\experiments\run_bound_tightness.py --instances 30 --out-dir A_prime_followup\results

# 可行性诊断：枚举 oracle / MILP / 证书 三重对照
py -3.14 A_prime_followup\experiments\run_feasibility_diagnostics.py --instances 300 --scaled-per-size 12

# 可行性理论：命题 1 核验 + 命题 2 最小反例搜索，并重写 docs/feasibility_theory.md
py -3.14 A_prime_followup\experiments\run_feasibility_theory.py --instances 400

# GQC 承诺 vs 问题可行性
py -3.14 A_prime_followup\experiments\run_gqc_diagnosis.py --instances 200

# 多资源预算耦合
py -3.14 A_prime_followup\experiments\run_coupled_budget.py --instances 90

# 可行性理论 P3：κ_eff 精确性（闭式 vs MILP，真实 T-Drive）+ 两阶段贪心完备性
py -3.14 A_prime_followup\experiments\run_prop45_verify.py --n 10 --small 40

# P5 大规模真实数据可行性诊断（T-Drive dense，60/120/240/480 人）
py -3.14 A_prime_followup\experiments\run_real_scale.py --workers 60,120,240,480 --instances 2

# GeoLife 跨数据集验证（第二份真实轨迹，结论与 T-Drive 一致）
py -3.14 A_prime_followup\experiments\run_real_scale.py --workers 60,120,240,480 --instances 2 --source geolife --urban osm

# P2 公平—覆盖—可行率 Pareto（真实 T-Drive）
py -3.14 A_prime_followup\experiments\run_pareto_quota.py --n 10 --theta 0,0.3,0.6,0.9 --kappas 0.5,0.75,1.0 --tiers 1.0,1.5

# 方法基线对照（A′ vs 普通/成本/随机贪心 vs exact vs GQC；§7-H 统计口径）
py -3.14 A_prime_followup\experiments\run_baselines.py --n 30 --theta 0,0.3,0.6 --out-dir A_prime_followup\results

# 公平口径对照（人数份额 vs 能力份额 vs Least-Selected；配对检验 + Holm）
py -3.14 A_prime_followup\experiments\run_fairness_baselines.py --n 40 --phis 0,0.95 --theta 0,0.3,0.6

# κ × slack Pareto（覆盖—偏差—排除差；GQC 两旋钮）
py -3.14 A_prime_followup\experiments\run_pareto_kappa_slack.py --n 20 --theta 0,0.3,0.6 --kappas 0.25,0.5,0.75,1.0 --slacks 0,1,2

# 预算 B 扫描（低/中/高预算，θ 档 × 倍率 0.4–2.0）
py -3.14 A_prime_followup\experiments\run_budget_sweep.py --n 10 --theta 0,0.3,0.6 --scales 0.4,0.6,0.8,1.0,1.2,1.6,2.0

# 三种恢复策略代价（加预算 / 降阈值 / 削配额，单维度最小松弛 + 复核）
py -3.14 A_prime_followup\experiments\run_recovery_strategies.py --n 10 --theta 0.6,0.9 --tiers 0.5,0.7,1.0

# 公平结论稳健性（分组口径 × 群体比例 × 异质度 × θ）
py -3.14 A_prime_followup\experiments\run_fairness_sensitivity.py --n 8 --theta 0,0.3 --phis 0,0.95 --schemes value,quantile,quantile_tied,adaptive --edges 0.2:0.8,0.3:0.7,0.4:0.6

# 群体数轴（分组档数 2 / 3 / 4）
py -3.14 A_prime_followup\experiments\run_group_count_sensitivity.py --n 8 --theta 0,0.3 --phis 0,0.95 --n-groups 2,3,4 --schemes quantile,quantile_tied

# P5 大规模真实可行性（三源：tdrive / porto / geolife）
py -3.14 A_prime_followup\experiments\run_real_scale.py --dataset tdrive --source tdrive --workers 60,120,240,480 --instances 2
py -3.14 A_prime_followup\experiments\run_real_scale.py --dataset porto --source porto --scale large --workers 60,120,240 --instances 2 --theta 0.3,0.6,0.9

# 候选池大小 × 网格规模（P106/P107）
py -3.14 A_prime_followup\experiments\run_k_grid_sweep.py --n 6 --kvals 6,12,24 --scales small,medium,large --theta 0.0,0.3,0.6

# 性质测试（空候选/零成本/同覆盖/单人组/单调子模）
py -3.14 -m pytest aprime\tests\test_properties.py aprime\tests\test_stats.py -q

# P0 约束语义独立审计（含故意违规的阳性对照，验证检测器本身有效）
py -3.14 A_prime_followup\experiments\audit_constraint_semantics.py --n 12 --theta 0,0.3,0.6

# P0 A′ 覆盖保证核验（拟阵 1/2 vs 背包无常数界 + 构造性反例）
py -3.14 A_prime_followup\experiments\run_greedy_bound_audit.py --n 30 --k 4 --theta 0,0.3,0.6
```

## 当前结论（可直接写进论文）

1. **可行性与算法失败必须分开报**：`floor_ok=False` 混着"算法没买到"和"配额本身买不起"。
   GQC 在紧预算下 167/200 实例主动压缩比例下界，且这些实例**全额下界全部不可行**——
   即压缩是定义必需，不是算法失败；另有 24/200 实例配额被整体放弃（`floor_ok=True` 属空真）。
2. **划分分组下可行性可闭式判定**（命题 1，400 实例 0 不一致，O(n log n)，自带见证解）。
3. **重叠分组使必要条件失效**（命题 2，给出了 3 人最小反例），且判定 NP-hard（命题 3，集合覆盖归约）。
4. **两阶段贪心**：可行实例上硬下界必达（完备性），不承诺常数覆盖比；P2 上 QG 覆盖 ≈ GQC 且偏差更小（40 个小实例 min QG/OPT_L = 0.89，完备性违反 0）。
5. **预算感知配额 κ_eff**：真实 T-Drive 上 80 个格，闭式判定与 MILP 0 不一致；κ_eff 从 0.08（θ=0.9, 紧预算）到 1.0（宽预算），说明同一 κ=1 的人数比例承诺在不同预算下可买性差异极大，必须先算 κ_eff 再评价 GQC。
6. **多资源预算使闭式筛查必失效**：把区域预算折成单一总量会把 11.1% 的不可行实例判成可行（2/3/4 区域分别为 2/3/5 例），故诊断必须以 MILP 为后端并输出“哪个资源超支多少”。
7. **大规模真实数据诊断仍毫秒级**：T-Drive dense 放大到 480 名真实参与者（32×32 网格），全部走 MILP 后端，单格诊断均值 0.12 s、最大 0.22 s；κ_eff 随预算档位近线性（0.5→0.54、0.8→0.82、1.0→1.0），与规模弱相关（480 vs 60 人差 < 0.04），验证命题 5 在真实大规模上的精确性。
8. **方法基线**：A′/exact = 0.969（带 95% CI）；去掉局部搜索掉 0.96，纯覆盖贪心掉 1.13；成本贪心/随机显著最差（large 效应）——“密度归一 + 局部搜索”各贡献一档（30 实例，Wilcoxon + Holm）。
9. **公平口径冲突**：人数份额规范比能力份额规范 `gqc_gap` 低 0.050（p=7.4e-17），但 `cfi_gap` 高 0.023；`exclusion_gap` 能力份额比人数份额高 0.148（p=7.6e-18, medium 效应）——能力份额规范把低能力者结构性挤出；`exclusion_gap` 才是该看的公平方向（40 实例 × 2 异质度 × 3 θ，配对检验 + Holm）。**适用条件**：上述数字是 `scheme=value` 单一口径；跨 4 种分组口径 × 3 种分档比例的稳健性见第 27 条（成立率仅 0.746），本条不得当作无条件结论引用。
10. **κ-slack**：κ=1, slack=0 时预算只买到 κ_eff=0.902（严格承诺买不起）；slack=2 抬到 κ_eff=1.0，覆盖 33.55→35.25 ——“最小松弛换覆盖”的定量版（20 实例 × 3 θ × 4 κ × 3 slack）。
11. **候选池与扩展性**：覆盖率随 k∈{6,12,24} 饱和（35.0→35.5→35.3），支持固定 k=12；网格放大到 large 时 A′/exact=0.99，诊断耗时 ≤0.4 ms（无规模瓶颈）。
12. **GeoLife 跨数据集**：480 人 T-Drive 与 GeoLife 的 κ_eff、可行率与毫秒级诊断结论一致，结论不依赖单一数据源。
13. **约束语义审计（P0）**：独立审计脚本在 36 格上确认 A′ 等 7 个方法 S1–S4 **零违规**；故意违规的基线被准确检出（mscta S1=21/S2=27、CFI S2=23），证明检测器有效（`docs/constraint_semantics_audit.md`）。
14. **覆盖保证核验（P0，重要修正）**：论文原条件 3 的 1−1/e 属**过度声明**——基数口径下可行域是划分拟阵的截断，界应为 **1/2**；步数（背包）口径下简单密度贪心**无常数保证**（构造性反例比值 0.0196，可任意趋 0），要 1−1/e 须用 Sviridenko 枚举贪心。论文与 Word 稿措辞已据此修正（`docs/theory_audit.md`）。
15. **引文核对（P0）**：5+1 条参考文献经 Crossref/OpenAlex 核验并补全 DOI/卷期页；纠正 Sviridenko 的 DOI 为 `10.1016/S0167-6377(03)00062-2`；正文补齐 `\cite{tdrive,osm,celis,calinescu}`（`docs/references_verified.md`）。
16. **Grab-Posisi 替换（数据侧，已落地）**：Porto Taxi 经 Figshare 镜像以 CC BY 4.0 获得（165.3 MiB，MD5 已核验，绕过 UCI 限速 19.4 KB/s）；当前版本为 **OD-only**，不含完整 POLYLINE 与 `CALL_TYPE`，因此只用于出租车 OD/规模/空间覆盖层，论文标为 `porto(real, OD-only)`。详见 `docs/data_alternatives_for_grab.md`。
17. **P1 复核（真实 T-Drive，40 格）**：θ=0/0.3/0.6/0.9 四档，配额可行率与 floor 满足率均 **1.000**；四象限全 `ok`；κ 被预算压缩 28/40、κ=0 为 0；平均合法人数从 73.3（θ=0）单调降到 8.4（θ=0.9），覆盖 34.9→13.2——θ 是"合法池收缩 → 覆盖塌陷"的主导量。
18. **P2 Pareto（真实 T-Drive，240 格）**：A′/GQC/QG 在 10 实例 × 4 θ × 3 κ × 2 预算档位上完成。原配额可行格子 172/240；QG 在所有可行格子 **0 违约**，不可行格子先报告原规格不可行再做最小削减（不再把松弛后 floor_ok 冒充原承诺）；QG/A′ 覆盖比最低 0.806、均值 0.978。θ=0.9、κ≥0.75 时原规格兑现率为 0，说明必须把“定义层不可行”与“算法层违约”分开报告。
19. **P3 复核**：真实 T-Drive 80 格 κ_eff 闭式判定与 MILP **0 不一致**；40 个小实例中两阶段贪心完备性 **0 违约**，QG/精确解覆盖比 min 0.889、mean 0.982（`docs/prop45_verify.md`）。
20. **P4 方法基线（30 实例 × 3 θ = 90 配对格）**：A′/exact = **0.9685**（均值 34.856 vs 36.033）；去局部搜索 −0.956、纯覆盖贪心 −1.133、成本贪心 **−4.667**（Cliff's δ=−0.806，large）、随机 −3.511（large）、GQC −2.578（large）、SA −0.300（negligible）。全部经 Wilcoxon + Holm（`results/baselines_compare.*`）。
21. **P4 公平口径对照（40 实例 × φ∈{0,0.95} × 3 θ = 240 格）**：`person_share` 压低 `gqc_gap`（0.060 vs 0.110）却抬高 `cfi_gap`；`capability_share` 反之，且把 `exclusion_gap` 拉到 **0.230**（vs person_share 0.082，配对差 −0.148，p≈7.6e−18，medium）。**注意**：该结论的普适性已由第 27 条检验并收紧，此处数字是 `scheme=value` 单一口径下的结果（`results/fairness_baselines.*`）。
22. **P4 κ×slack Pareto（720 格）**：κ=1、slack=0 时预算只买到 κ_eff=0.902（严格承诺买不起），slack 加到 1/2 抬到 0.995/1.000，覆盖 33.55→35.25（`results/pareto_kappa_slack.*`）。
23. **Porto 第三真实来源已接入管线**：归一化 334 万行、实测 cps（8×8→2 / 16×16→3 / 32×32→5）、`source="porto"` 与 `tdrive` 对称。P1 在 `porto_small` 上跑通 40 格（θ=0/0.3/0.6/0.9 平均合法人 38.9→3.6，覆盖 16.5→5.0）。**口径**：`porto(real, OD-only)` + `duration=estimated_from_distance`——当前镜像无中间 GPS 点，时长由距离估计，不得写成轨迹级实测。
24. **预算 B 扫描（新增，§7-C）**：倍率 0.4–2.0 共 210 格。θ=0/0.3 处可行率在倍率 1.0 处从 0 相变到 1.00，κ_eff 与倍率近线性（0.442/0.617/0.775 → 1.000）；覆盖在 1.6 倍后饱和（θ=0：48.80→50.40；θ=0.3：43.50→43.90）。**关键发现**：θ=0.6 时即使预算放大到 2.0 倍，可行率仍卡在 **0.40**、κ_eff 停在 0.917——这类不可行**与预算无关**，是合法池凑不齐各组下界，加预算永远救不回来（`results/budget_sweep_tdrive.*`）。
25. **三种恢复策略代价（新增，§7-E）**：60 格中不可行 53 格。**单维度**可恢复率：加预算 **0.151**、降阈值 **0.000**、削配额 **1.000**；全部经 `diagnose` 复核确为可行（预算 8、阈值 0、配额 53）。代价极不对称：削配额平均需削 **6.64 个名额**、恢复后覆盖仅 **17.17**；而加预算一旦可用需 **+71.4% 预算**、恢复后覆盖 **34.50**（约为前者的 2 倍）。即「削配额」万能但昂贵，「加预算」稀有但保覆盖；降阈值单独使用完全无效（瓶颈是人数而非满意度）。冲突类型：`group_headcount` 78、`total_headcount` 45、`budget` 8（`results/recovery_strategies_tdrive.*`）。
26. **P5 Porto 大规模（新增）**：`porto_large`（32×32）60/120/240 人 × 4 预算档位 × 3 θ = 72 格，0 错误。与 T-Drive/GeoLife 同构：档位 <1.0 可行率 0.00、≥1.0 为 1.00；κ_eff 与档位近线性（0.54/0.78/1.00/1.00），随规模几乎不变（60→240 人差 <0.02）；平均合法人 104.8→454.7。**耗时口径须收紧**：71/72 格诊断 ≤0.014 s，但 60 人/θ=0.3/档位 1.0 的 1 格出现 **4.75 s** 的 MILP 离群，故不能再笼统宣称"全部毫秒级"，应报「比例 ≤ 阈值 + 离群值」（`results/real_scale_feasibility_porto.*`）。
27. **公平结论稳健性（新增，§7-D；重要收窄）**：8 实例 × 4 分组口径 × 3 分位切点 × 2 φ × 2 θ = **256 格**。核心主张「capability_share 的 exclusion_gap > person_share」只在 **0.746** 的格子成立——**不是普适规律**：最弱 `quantile(0.2–0.8)` 仅 **0.531**，最强 `quantile_tied(0.4–0.6)` 达 **0.906**。均值方向仍一致（exclusion_gap 人数 0.092 vs 能力 0.290）。且 `person_share` 在**三项指标同时占优**：覆盖 42.918 vs 36.562、gqc_gap 0.062 vs 0.134、exclusion_gap 0.092 vs 0.290——能力份额规范未在任何一项换来优势。异质度/阈值作用：φ=0.95 成立率 0.875 vs φ=0 的 0.617；θ=0 的 0.820 vs θ=0.3 的 0.672。**`adaptive` 未触发**（数值与 value 逐位相同，`_tie_dominated` 在 tdrive_small、θ≤0.3 下恒为假），不能算作第四种独立口径（`results/fairness_sensitivity_tdrive.*`）。
28. **`adaptive` 分组口径已补实现（工程修正）**：`GROUP_SCHEMES` 与 `capability_groups` 原先只在文档中承诺 `adaptive`，实际未实现（调用会报 `unknown scheme`）。现按 `_tie_dominated` 判据在值分桶与排名分桶间自动切换；同时给 `capability_groups` 增加 `edges` 参数（默认 0.30/0.70，向后兼容）以支持群体比例扫描。测试 131 项全通过。
29. **群体数轴（新增，§7-D 补齐）**：分组模块已支持 `n_groups∈{2,3,4}`（3 档沿用 history 标签 tight/two/ample 逐位可复现，其它档用 `g0..g{n-1}`，`g0` 为最低能力档；`value` 方案由 `|F_u|` 天然三档、其它档数显式报错）。实验 8 实例 × 2 θ × 2 φ × 2 分组口径 × 3 档数 = **192 格**。**主结论**：把「人数份额在覆盖与 `gqc_gap` 上同时不劣于能力份额」作为可操作判据，成立率在 2/3/4 档分别为 **0.484 / 0.531 / 0.500**——五成附近徘徊，**不随分档变细而提高**，故公平结论只能给带分档条件的陈述。维度分解：`gqc_gap` 不劣 0.891/0.781/0.828 明显高于覆盖不劣 0.594/0.750/0.672，即人数份额在"名额分配"上更稳、在"覆盖"上不稳定占优。**退化**：4 档 `quantile_tied` 平均非空组仅 **3.44**（`quantile` 为 4.00），空档上 `gqc_gap` 不可判读。**口径**：`exclusion_gap` 按能力中位数二分定义、与 `n_groups` 无关，只作参照（0.797/0.719/0.812），不得读成"档数影响公平"（`results/group_count_sensitivity_tdrive.*`）。测试增至 **135 项**全通过。

## 已知边界

* 真实数据规模仍偏小（T-Drive 小实例 9–77 合法人）；大规模可行率声明需上 `aprime.dense` 批量管线，否则论文只做中小规模 + 精确对照，不做过度声明。
* 偏好层无真实来源（T-Drive 承载参与者、OSM 承载城市属性、偏好恒合成），论文“数据可得性声明”须三层分开表述。
* `screen()` 的预算条件只在“群体构成划分”时精确；重叠时退化为 `max_g` 下界（已在 `quota.py` 实现并说明）。
* 命题 4 的覆盖保证仅在“预留不损失 Δ=0”时成立；Δ>0 的一般情形目前只给经验结果（min QG/OPT_L = 0.89），论文应明确是经验而非定理。

## 未完成项（依赖外部资源，非代码可完成）

研究路线 §7 的 F 类（真实偏好与外部效度）与 G 类（LLM 完整固化）**不在本轮“可行性优先”主线范围内**，且均依赖外部资源，本轮无法用代码实现：

| 类别 | 未完成项 | 外部依赖 |
|---|---|---|
| F-1 | 伦理审批、知情同意、数据最小化 | 机构伦理审查流程 |
| F-2 | 样本量目标、排除标准、招募、参与者补偿 | 真实招募 + 预算 |
| F-3 | 路线二选一/多选一偏好实验 | 真实参与者 + 实验平台 |
| F-4 | 自陈偏好 vs 轨迹推断 vs 合成画像对比 | 需真实偏好数据（当前无） |
| F-5 | 偏好预测误差及其对阈值/覆盖/公平的影响 | 需真实偏好数据 |
| F-6 | 群体间样本量与测量偏差分析 | 需真实偏好数据 |
| G-1 | LLM 完整固化（模型版本/提示词/温度/token/成本/失败补齐） | 需 LLM API 访问 |
| G-2 | 多模型/多种子/提示扰动影响覆盖 | 需 LLM API 访问 |
| G-3 | 验证器对 LLM 输出的安全约束实测 | 需 LLM API 访问 |
| A-1 | 约束语义独立复核（人工审阅 + 自动化审计） | **已完成自动化部分**：`docs/constraint_semantics_audit.md` + `results/constraint_semantics_audit.{json,md}`（A′ 等方法 S1–S4 零违规，阳性对照被检出）；仍需人工签字确认 |
| B-1 | A′ 覆盖保证独立核验 | **已完成**：`docs/theory_audit.md` + `results/greedy_bound_audit.{json,md}`。结论：条件 3 的 1−1/e 属过度声明——基数口径应为 **1/2**（拟阵截断），步数（背包）口径**无常数保证**（构造性反例比值 0.0196）；论文措辞已按此修正 |
| H-1 | 引文 DOI/卷期逐项核对 | **已完成**：`docs/references_verified.md`（Crossref/OpenAlex 核验 5 条，纠正 Sviridenko 的 DOI 为 `...00062-2`，补全卷期页与正文 `\cite`） |
| C-2 | 预算 B 扫描（低/中/高预算） | **已完成**：`results/budget_sweep_tdrive.{json,md}`（210 格）。倍率 1.0 处可行率相变、覆盖在 1.6 倍后饱和、θ=0.6 出现**与预算无关**的不可行（倍率 2.0 仍卡 0.40） |
| E-3 | 三种恢复策略代价比较 | **已完成**：`results/recovery_strategies_tdrive.{json,md}`（60 格）。单维度可用率：加预算 0.151 / 降阈值 0.000 / 削配额 1.000；代价不对称（覆盖 34.50 vs 17.17） |
| D-5 | 改变群体比例、能力异质度、分组口径检验公平收益稳定性 | **已完成全部四轴**：`results/fairness_sensitivity_tdrive.{json,md}`（256 格，比例/口径/异质性）与 `results/group_count_sensitivity_tdrive.{json,md}`（192 格，**群体数 2/3/4**）。主结论成立率 2/3/4 档为 0.484/0.531/0.500，不随档数收敛；论文已改为条件性陈述 |

其中 F/G 的“不可行”已在论文中如实降级：偏好恒为合成、真实偏好验证列为局限（§3.12），LLM 仅作可选候选生成器（不作核心创新）。所有已完成实验的证据见 `results/` 与 `paper/section5_experiments.md`（§5.1–§5.11）。

