# GQC 与可行性诊断的耦合统计

实例 **200** 个（5–12 名参与者，`steps`/`count` 两种预算口径，θ∈{0,0.2,0.4,0.6}，`min_rep∈{0,1}`）。

| 象限 | 含义 | 实例数 | 占比 |
|---|---|---|---|
| 满足 floor 且问题可行 | 正常 | 200 | 100.0% |
| 违反 floor 但问题可行 | **算法失败**（该被改进的部分） | 0 | 0.0% |
| 违反 floor 且问题不可行 | **问题侧不可行**（不该记在算法头上） | 0 | 0.0% |
| 满足 floor 但问题不可行 | 逻辑上不可能（出现即 bug） | 0 | 0.0% |

## 配额承诺本身的代价

| κ_eff | 含义 | 实例数 | 其中全额下界确实不可行 |
|---|---|---|---|
| = 0 | 配额承诺整体放弃（一个名额都不承诺） | 24 | 24 |
| (0, 1) | 比例下界被预算压缩 | 167 | 167 |
| = 1 | 全额比例下界 | 9 | 3 |

* `kappa_eff < 1`（GQC 为了装进预算而主动放宽比例下界）：**167/200**（83.5%）
* 其中「按 κ=1 全额下界确实不可行」：**167/167**
* `kappa_eff = 0`（配额被整体放弃）：**24/200**——这类实例上 `floor_ok=True` 是**空真**（没有承诺，自然没有违约），不能算作「GQC 公平性得到满足」，报告时必须单列。

这两行是论文里必须写清的区分：**「配额本身要价过高」是定义问题，「算法没买到 floor」是实现问题**。以往把二者混在一个 `floor_ok` 指标里，会把定义层的不可行算成方法失败，从而系统性低估方法在真正可解实例上的表现。

## 逐实例明细（前 20 条）

| # | n | 口径 | θ | k0 | κ_eff | floor_ok | 配额可行 | 状态 |
|---|---|---|---|---|---|---|---|---|
| 0 | 9 | count | 0.0 | 6 | 0.7 | True | True | feasible |
| 1 | 12 | steps | 0.2 | 7 | 0.7 | True | True | feasible |
| 2 | 11 | steps | 0.2 | 8 | 0.65 | True | True | feasible |
| 3 | 6 | steps | 0.6 | 9 | 0.0 | True | True | feasible |
| 4 | 10 | count | 0.6 | 6 | 0.75 | True | True | feasible |
| 5 | 10 | steps | 0.0 | 7 | 0.7 | True | True | feasible |
| 6 | 6 | steps | 0.4 | 8 | 0.55 | True | True | feasible |
| 7 | 8 | steps | 0.2 | 9 | 0.5 | True | True | feasible |
| 8 | 7 | count | 0.0 | 6 | 0.75 | True | True | feasible |
| 9 | 8 | steps | 0.2 | 7 | 0.55 | True | True | feasible |
| 10 | 10 | steps | 0.6 | 8 | 0.45 | True | True | feasible |
| 11 | 10 | steps | 0.2 | 9 | 0.65 | True | True | feasible |
| 12 | 9 | count | 0.0 | 6 | 0.85 | True | True | feasible |
| 13 | 6 | steps | 0.0 | 7 | 0.4 | True | True | feasible |
| 14 | 12 | steps | 0.4 | 8 | 0.9 | True | True | feasible |
| 15 | 5 | steps | 0.6 | 9 | 0.0 | True | True | feasible |
| 16 | 5 | count | 0.0 | 6 | 0.8 | True | True | feasible |
| 17 | 8 | steps | 0.4 | 7 | 0.35 | True | True | feasible |
| 18 | 10 | steps | 0.6 | 8 | 0.3 | True | True | feasible |
| 19 | 9 | steps | 0.6 | 9 | 0.4 | True | True | feasible |
