# 帕雷托最小松弛证书：4 维扩展（archive-v2 扩展）

对不可行划分结构实例，分**四个方向**求最小松弛倍数：预算扩大倍数、阈值放宽倍数（原 θ / 新 θ）、下界削减倍数、**参与者池扩大倍数**（新 n_workers / 原 n_workers）。倍数 ≥ 1，越接近 1 越易修复。

`unfixable` 表示该方向放大到 8 倍仍不可行——这类不可行不是该维度能解决的。

| 构造类型 | θ | 实例 | 失败原因 | 预算倍数 | 阈值倍数 | 下界倍数 | 参与者池倍数 |
|---|---:|---:|---|---:|---:|---:|---:|
| A_budget_bound | 0.30 | 0 | infeasible:budget | 1.67 | unfixable | 1.50 | unfixable |
| A_budget_bound | 0.30 | 1 | infeasible:budget | 1.67 | unfixable | 1.50 | unfixable |
| A_budget_bound | 0.30 | 2 | infeasible:budget | 1.67 | unfixable | 1.62 | unfixable |
| A_budget_bound | 0.60 | 0 | infeasible:budget | 1.67 | unfixable | 1.62 | unfixable |
| A_budget_bound | 0.60 | 1 | infeasible:budget | 1.67 | unfixable | 1.50 | unfixable |
| A_budget_bound | 0.60 | 2 | infeasible:budget | 1.67 | unfixable | 1.50 | unfixable |
| B_headcount_bound | 0.30 | 0 | infeasible:headcount(ample) | unfixable | unfixable | 1.42 | unfixable |
| B_headcount_bound | 0.30 | 1 | infeasible:headcount(ample) | unfixable | unfixable | 1.33 | unfixable |
| B_headcount_bound | 0.30 | 2 | infeasible:headcount(ample) | unfixable | unfixable | 1.42 | unfixable |
| B_headcount_bound | 0.60 | 0 | infeasible:headcount(ample) | unfixable | unfixable | 1.50 | unfixable |
| B_headcount_bound | 0.60 | 1 | infeasible:headcount(ample) | unfixable | unfixable | 1.40 | unfixable |
| B_headcount_bound | 0.60 | 2 | infeasible:headcount(ample) | unfixable | unfixable | 1.41 | unfixable |

## 读法

* **前三维改约束，第四维改可行域参与者规模**：预算=加钱、阈值=降要求、下界=减名额，参与者池=招募更多人（固定原预算与原下界，只增加候选参与者数量）。
* 参与者池维度在**固定原预算 budget0 与原下界 floors**下二分，隔离了预算与约束变化，因此能与预算维度区分开：若预算方向 unfixable 但参与者池方向可修，说明问题在「可用参与者不足」而非「钱不够」。
* 4 维帕雷托点集见 json 的 `pareto_points`：不存在另一个点在四个方向上同时 ≤ 且至少一个 <。
* 用途是**决策支持而非算法保证**：告诉决策者“至少放松哪个方向多少”，并区分四种修复路径（加钱 / 降要求 / 减名额 / 扩大招募池）。
