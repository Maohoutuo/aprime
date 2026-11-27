# 可行性诊断、配额冲突定位与最小松弛（任务二验证）

* 小实例：**302** 个（手工构造 8 + 随机 300，跳过 6 个规格非法实例；跳过是 `QuotaSpec.validate()` 主动拒绝，不是静默丢弃）
  * 可行 154 个；快速筛查即可判不可行 144 个；需要精确搜索才能判不可行 4 个
* 枚举 oracle 对照（可行性 + 三种单维度最小松弛）：不一致 **0**
* MILP 后端对照同一 oracle：不一致 **0**
* 松弛证书复核（按建议改动后必须可行）：失败 **0**
* 较大实例 48 个（参与者 8,12,20,30）：结论不一致 / 筛查误判 / 证书失败 **0**，平均耗时 0.0101s

## 关键结论：分组是划分时，可行性可闭式判定

本模型里 `g(u)` 若是**单一属性**，每个参与者只属于一个群体（群体构成划分），则：

1. 每个组合法人数 ≥ `L_g`、且 `Σ_g L_g` ≤ 合法总人数 ⇒ 名额可满足；
2. 每组各取 `L_g` 条最便宜合法路线即可同时满足下界（组是划分，取到的参与者互不重复），
   于是 `Σ_g（组内最便宜的 L_g 条成本）≤ B` ⇔ 预算不冲突；
3. 上界只需 `L_g ≤ U_g` 即可同时满足。

也就是 `screen()` 的三个必要条件在**划分结构**下同时是充分的。这一版实验如实暴露了这一点：`infeasible:joint` 只出现在**重叠分组**或上界与人数共同作用的边界上，其余全部由筛查直接命中。对论文有两层含义：

* 正面：给出一个 O(n log n) 的**精确**可行性判定，可作为算法一节的性质 1；
* 警示：若只报告这种划分分组，「可行性诊断」不构成算法贡献。必须引入**重叠分组**（同一人同属能力组与地区组）或**路线成本依赖覆盖选择**，问题才真正需要 MILP/组合优化，冲突定位与不可行证书才有区分度。

重叠分组还带来一个必须写进论文的细节：逐组最便宜之和会**高估**最低成本（同一人可同时顶两个名额），因此重叠时 `screen()` 只能退到`max_g（组内最便宜 L_g 条之和）` 这个仍成立的下界，否则会把可行实例误判为预算不足。

## 手工冲突实例的结论与建议

| 实例 | 诊断状态 | 冲突原因 | 最小预算增量 | 最小阈值降幅 | 最小下界削减 |
|---|---|---|---|---|---|
| group_headcount_short | infeasible:screen | group_headcount | - | 0.3 | 1 |
| budget_short | infeasible:screen | budget | 2.0 | - | 1 |
| threshold_short | infeasible:screen | group_headcount, total_headcount | - | 0.1 | 1 |
| joint_conflict | infeasible:screen | budget | 1.0 | - | 1 |
| feasible_tight | feasible |  | 0.0 | 0.0 | 0 |
| upper_bounded_feasible | feasible |  | 0.0 | 0.0 | 0 |
| overlap_joint_conflict | infeasible:joint | joint, relax:budget, relax:quota | 1.0 | - | 1 |

## 较大实例（筛查 + MILP + 证书）

| 参与者 | 可行 | 与 MILP 一致 | 筛查可靠 | 全部证书 | 耗时(s) |
|---|---|---|---|---|---|
| 8 | True | True | True | True | 0.0049 |
| 8 | True | True | True | True | 0.0008 |
| 8 | True | True | True | True | 0.0005 |
| 8 | False | True | True | True | 0.0004 |
| 8 | True | True | True | True | 0.0012 |
| 8 | False | True | True | True | 0.0166 |
| 8 | True | True | True | True | 0.0002 |
| 8 | True | True | True | True | 0.003 |
| 8 | True | True | True | True | 0.0007 |
| 8 | False | True | True | True | 0.0005 |
| 8 | True | True | True | True | 0.0007 |
| 8 | False | True | True | True | 0.0192 |
| 12 | True | True | True | True | 0.0023 |
| 12 | True | True | True | True | 0.0273 |
| 12 | True | True | True | True | 0.0076 |
| 12 | True | True | True | True | 0.0232 |
| 12 | True | True | True | True | 0.0971 |
| 12 | True | True | True | True | 0.0003 |
| 12 | True | True | True | True | 0.0117 |
| 12 | True | True | True | True | 0.0543 |
| 12 | True | True | True | True | 0.0114 |
| 12 | True | True | True | True | 0.0071 |
| 12 | True | True | True | True | 0.0082 |
| 12 | True | True | True | True | 0.006 |
| 20 | True | True | True | True | 0.0054 |
| 20 | True | True | True | True | 0.0063 |
| 20 | True | True | True | True | 0.0063 |
| 20 | True | True | True | True | 0.0052 |
| 20 | True | True | True | True | 0.0064 |
| 20 | True | True | True | True | 0.0055 |
| 20 | True | True | True | True | 0.005 |
| 20 | True | True | True | True | 0.0063 |
| 20 | False | True | True | True | 0.04 |
| 20 | True | True | True | True | 0.0062 |
| 20 | True | True | True | True | 0.0056 |
| 20 | True | True | True | True | 0.0013 |
| 30 | True | True | True | True | 0.0062 |
| 30 | True | True | True | True | 0.0063 |
| 30 | True | True | True | True | 0.0058 |
| 30 | True | True | True | True | 0.0059 |
| 30 | True | True | True | True | 0.0049 |
| 30 | True | True | True | True | 0.0053 |
| 30 | True | True | True | True | 0.0056 |
| 30 | True | True | True | True | 0.0062 |
| 30 | True | True | True | True | 0.0056 |
| 30 | True | True | True | True | 0.0059 |
| 30 | False | True | True | True | 0.0208 |
| 30 | True | True | True | True | 0.0013 |
