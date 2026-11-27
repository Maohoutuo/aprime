# 帕雷托最小松弛证书（实验方向 E）

对不可行划分结构实例，分三个方向求**最小松弛倍数**：预算扩大倍数、阈值放宽倍数（原 θ / 新 θ）、下界削减倍数。倍数 ≥ 1，越接近 1 越易修复。

`unfixable` 表示该方向放大到 8 倍仍不可行——这类不可行不是钱能解决的。

| 构造类型 | θ | 实例 | 失败原因 | 预算倍数 | 阈值倍数 | 下界倍数 |
|---|---:|---:|---|---:|---:|---:|
| A_budget_bound | 0.30 | 0 | infeasible:budget | 1.67 | unfixable | 1.50 |
| A_budget_bound | 0.30 | 1 | infeasible:budget | 1.67 | unfixable | 1.50 |
| A_budget_bound | 0.30 | 2 | infeasible:budget | 1.67 | unfixable | 1.62 |
| A_budget_bound | 0.60 | 0 | infeasible:budget | 1.67 | unfixable | 1.62 |
| A_budget_bound | 0.60 | 1 | infeasible:budget | 1.67 | unfixable | 1.50 |
| A_budget_bound | 0.60 | 2 | infeasible:budget | 1.67 | unfixable | 1.50 |
| B_headcount_bound | 0.30 | 0 | infeasible:headcount(ample) | unfixable | unfixable | 1.42 |
| B_headcount_bound | 0.30 | 1 | infeasible:headcount(ample) | unfixable | unfixable | 1.33 |
| B_headcount_bound | 0.30 | 2 | infeasible:headcount(ample) | unfixable | unfixable | 1.42 |
| B_headcount_bound | 0.60 | 0 | infeasible:headcount(ample) | unfixable | unfixable | 1.50 |
| B_headcount_bound | 0.60 | 1 | infeasible:headcount(ample) | unfixable | unfixable | 1.40 |
| B_headcount_bound | 0.60 | 2 | infeasible:headcount(ample) | unfixable | unfixable | 1.41 |

## 读法

* 每个实例失败原因决定了**哪些方向能修**：`infeasible:budget` 可由加预算或放宽阈值修复；`infeasible:headcount(g)` 是某组合法人数不够，**加预算无效**，只能削减下界或扩大候选池。
* 这条区分就是本实验的主要发现：**不可行性诊断若不报原因，就无法给出可执行的修复建议**。
* 帕雷托点集见 json 的 `pareto_points`：不存在另一个点在三个方向上同时 ≤ 且至少一个 <。
* 用途是**决策支持而非算法保证**：告诉决策者“至少放松哪个方向多少”，可与预算方谈判。
