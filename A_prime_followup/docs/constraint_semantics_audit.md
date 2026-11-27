# 约束语义独立审计（P0 / A-1）

审计对象：`aprime` 选择模型与全部求解器的输出语义。
审计日期：2026-11-25
审计方式：① 代码—论文逐条对照（人工）；② 独立审计脚本 `experiments/audit_constraint_semantics.py` 在真实 T-Drive 上自动复核（含阳性对照）。

> **结论摘要**：A′ 及其变体在 36 个格子（12 实例 × 3 θ）上 **S1–S4 零违规**；
> 故意违规的基线被准确检出（`mscta` S1=21、S2=27；`capacity_CFI` S2=23），
> 证明审计不是“放过一切”。同时登记 6 项语义细节，其中 3 项需投稿前在正文显式声明。

---

## 一、五条语义：论文定义 ↔ 代码实现 ↔ 实测

| 编号 | 论文/文档声明 | 代码位置 | 实现口径 | 实测违规 |
|---|---|---|---|---|
| **S1** 每人至多一条 | §2.1「每位参与者至多选择一条路线」 | `model.SelectionProblem.feasible`；`solvers/greedy.py` 的 `used_w` / `used` 去重；`local_search` 的 `rest` 语义 | 三条路径独立重复检查：贪心去重、局部搜索剔除旧元素、`feasible()` 终检 | **0 / 36** |
| **S2** 满意度硬下界 | §2.1「S_u(r_u) ≥ θ_u」为**硬约束**（非目标项） | `model.is_eligible`：`c.sat >= theta_of(wid) - 1e-12` | absolute 口径为绝对阈值；relative 口径为 `θ·max_r S_u(r)`（`_resolve_relative_theta`） | **0 / 36** |
| **S3** 总预算不超 | §2.1「Σ\|r_u\| ≤ B」或「\|Ω\| ≤ B」 | `model.SelectionProblem.cost` / `budget`；`cfg.budget_kind` ∈ {steps, count} | steps = `Σ len(path)`；count = 选中条数；终检 `≤ B + 1e-9` | **0 / 36** |
| **S4** 路线来自候选池 | §2.4「候选池 C_u 与 θ 无关」 | `model.make_problem`；所有求解器只遍历 `problem.candidates` / `problem.eligible` | 审计按对象身份（`id()`）比对，防止“凭空造路线” | **0 / 36** |
| **S5** 配额下界兑现 | 命题 4「可行 ⇒ 硬下界必达」 | `solvers/gqc.py`（软配额 + κ_eff）；QG 硬下界见 `run_pareto_quota.quota_greedy` | **仅 QG 承诺硬下界**；A′/GQC 不承诺 | 见 P2/P3（QG floor 违约 0） |

---

## 二、审计方法与阳性对照

### 2.1 独立复核原则

审计脚本**不读取方法内部状态**（不看 `info["floor_ok"]` 之类自述），而是：

1. 从 `Candidate` 对象独立重算 `wid` 重复、`sat` 与 `theta_of(wid)` 比较、`steps` 求和；
2. 用 `id(c) ∈ {id(x) for x in problem.candidates}` 检查路线来源；
3. 记录浮点容差的实际擦碰次数（θ 带 1e-12、预算带 1e-9）。

### 2.2 阳性对照（审计有效性的必要条件）

若审计在**故意违规**的方法上也报 0 违规，说明检测器失效、审计结论不可信。因此引入：

* `mscta_greedy`：故意忽略 θ、允许一人多名额（东华式基线，见 `docs/baselines_assumptions.md`）；
* `capacity_greedy`：故意按能力排序且不检查 θ（CFI 型）。

**实测**：`mscta` 被检出 S1=21 格、S2=27 格；`capacity_CFI` 被检出 S2=23 格。
→ 检测器有效（脚本输出 `positive_control_detected: true`）。

### 2.3 审计结果（`results/constraint_semantics_audit.{json,md}`）

| 方法 | 格数 | S1 | S2 | S3 | S4 | 覆盖均值 |
|---|---:|---:|---:|---:|---:|---:|
| A′ | 36 | 0 | 0 | 0 | 0 | 34.64 |
| greedy_noLS | 36 | 0 | 0 | 0 | 0 | 33.67 |
| coverage_greedy | 36 | 0 | 0 | 0 | 0 | 33.61 |
| cost_greedy | 36 | 0 | 0 | 0 | 0 | 30.28 |
| GQC | 36 | 0 | 0 | 0 | 0 | 32.06 |
| random | 36 | 0 | 0 | 0 | 0 | 30.81 |
| SA | 36 | 0 | 0 | 0 | 0 | 34.08 |
| capacity_CFI（故意违规） | 36 | 0 | 23 | 0 | 0 | 26.58 |
| mscta（阳性对照） | 36 | 21 | 27 | 0 | 0 | 35.08 |

---

## 三、语义细节与风险登记

以下 6 项是“代码没做错、但必须显式声明否则会被误读”的地方。

### D1（须在正文声明）θ 的浮点容差 1e-12

`is_eligible` 用 `sat ≥ θ − 1e-12`。若某候选恰好 `sat = θ − 5e-13`，会被判合法。
实测 36 格中 **θ 边界擦碰 0 次**，故不影响结论；但论文应写明“硬下界在 1e-12 容差内判定”。

### D2（须在正文声明）预算的浮点容差 1e-9

`cost ≤ B + 1e-9`。实测预算擦碰 5–21 次/方法（A′ 15/36），是**预算被用满到边界**的正常现象，
非超支。论文应写明“预算在 1e-9 容差内视为不超”。

### D3（须在正文声明）密度口径随预算类型切换

`greedy(ratio=None)` 时：`budget_kind="steps"` → 按 `Δf/步数` 密度；`"count"` → 按纯增益 `Δf`。
这是标准做法（步数预算下密度比才有意义），但表 1 的 B 是步数预算，正文必须写明“密度贪心”，
否则“贪心”一词会被理解为纯增益。

### D4（已在文中声明）A′/GQC 不承诺硬比例下界

只有 QG 承诺。因此 `floor_ok=False` 对 A′/GQC 不是缺陷；论文已用“定义层 vs 算法层”二分说明。

### D5（已在文中声明）分组只收录合法池内的人

`capability_groups` 对 `|F_u(θ)| = 0` 的人返回 `None`（不进任何组），故份额分母是**合法池**而非全体。
这与 §2.1 的“配额口径必须事先声明”一致，论文须固定这一口径（不能按结果挑口径）。

### D6（代码冗余、无行为影响）`local_search` 的 `new in cur`

1-swap 中 `if new in cur or new.wid in {c.wid for c in rest}`：前者按 dataclass 值相等判断，
后者按 `wid` 判断；因 `Candidate` 含 `wid`，值相等只可能对同一对象成立，故前者冗余。
**无行为影响**，但若未来给 `Candidate` 增加非唯一字段（如时间戳），此处可能误跳过，
建议改为对象身份比较（`any(new is c for c in cur)`）。已登记为清理项，非正确性问题。

---

## 四、独立审阅签字清单（供第二位审阅人逐项确认）

| # | 审阅项 | 如何复核 | 确认 |
|---|---|---|---|
| 1 | S1 每人至多一条 | 读 `greedy.py` 的 `used_w`、`local_search` 的 `rest`；跑 `pytest tests/test_properties.py` | ☐ |
| 2 | S2 θ 为硬约束而非加权项 | 确认 `cfg.theta` 只在 `is_eligible` 中出现，`evaluate` 的 `pss_mean` 不参与目标 | ☐ |
| 3 | S3 预算口径 steps/count 二选一且一致 | 确认 `cost` 与 `cfg.budget_kind` 分支一致；跑审计脚本看 S3=0 | ☐ |
| 4 | S4 候选池与 θ 无关 | 确认 `build_candidates` 不接收 θ 参数 | ☐ |
| 5 | S5 只有 QG 承诺硬下界 | 确认 `gqc.py` 的 `floor_ok` 语义与 `run_pareto_quota` 的 QG 语义 | ☐ |
| 6 | 配额口径为合法池人数份额 | 读 `groups.capability_groups` 的 `_n_eligible` 与 `_label` | ☐ |
| 7 | D1/D2 容差已在正文声明 | 检查 §2.1 与附录 | ☐ |
| 8 | D3 密度口径已在正文声明 | 检查 §2.1 算法描述 | ☐ |
| 9 | 阳性对照被检出 | 跑 `audit_constraint_semantics.py`，确认 `positive_control_detected: true` | ☐ |
| 10 | 审计脚本可复现 | 用 README 的复现命令重跑，比对 `constraint_semantics_audit.json` | ☐ |

---

## 五、复现命令

```powershell
py -3.14 A_prime_followup\experiments\audit_constraint_semantics.py --n 12 --theta 0,0.3,0.6
py -3.14 -m pytest aprime\tests\test_properties.py -q
```
