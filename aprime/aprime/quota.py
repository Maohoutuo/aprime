# -*- coding: utf-8 -*-
"""群体名额约束的统一规格（创新点 2 / 任务二的输入层）。

`groups.py` 里的 GQC 只给出"目标名额"这一种软配额，本模块把配额提升为**硬约束**：

    每人至多一条路线
    L_g ≤ |S ∩ G_g| ≤ U_g          （群体下界 / 上界，整数名额）
    Σ_{u∈S} c_u ≤ B                （预算，人数或步数）

`QuotaSpec` 只描述约束，不含求解逻辑；求解与诊断在 `diagnostics.py`。
上界默认不设（``upper=None``），因为论文主模型的公平要求是"下界式代表权"，
上界只用于复现 GQC 的防集中行为。

口径必须在跑实验前声明（方案 §3.3）：配额按**合法池**（θ 过滤后）的人计，
而不是按全体候选计。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .model import Candidate, SelectionProblem


@dataclass
class QuotaSpec:
    """`lower[g]` / `upper[g]` 是整数名额；缺省组视为 [0, +inf)。

    `mbudget` 给定时，**资源容量取代**单一步数预算（`problem.budget` 被忽略）：
    每个资源配置各自的容量，可行性由所有资源同时满足决定。该字段默认为 `None`，
    保持历史单预算行为完全不变。
    """

    lower: Dict[str, int] = field(default_factory=dict)
    upper: Optional[Dict[str, int]] = None
    name: str = ""
    mbudget: Optional[MultiResourceBudget] = None

    def __post_init__(self) -> None:
        self.lower = {g: int(v) for g, v in self.lower.items()}
        if self.upper is not None:
            self.upper = {g: int(v) for g, v in self.upper.items()}
        bad = [g for g, v in self.lower.items() if v < 0]
        if bad:
            raise ValueError(f"negative lower bound for groups {bad}")
        if self.mbudget is not None:
            self.mbudget.validate()

    @property
    def groups(self) -> List[str]:
        gs = set(self.lower)
        if self.upper:
            gs |= set(self.upper)
        return sorted(gs)

    def lower_of(self, g: str) -> int:
        return int(self.lower.get(g, 0))

    def upper_of(self, g: str) -> float:
        if self.upper is None:
            return float("inf")
        return float(self.upper.get(g, float("inf")))

    def total_lower(self) -> int:
        return sum(self.lower.values())

    def total_upper(self) -> float:
        return sum(self.upper_of(g) for g in self.groups) if self.upper else float("inf")

    def validate(self) -> None:
        for g in self.groups:
            if self.lower_of(g) > self.upper_of(g):
                raise ValueError(f"group {g!r}: lower {self.lower_of(g)} > upper {self.upper_of(g)}")


@dataclass(frozen=True)
class MultiResourceBudget:
    """路线选择使用的多维资源预算。

    `caps` 给出每个资源的容量；`region_of_cell` 将空间格映射到资源名。
    默认把 `(x, y)` 按 `x % n_resources` 分区，适合原型和可复现实验；正式数据应
    传入真实行政区/道路分区映射。它与 `QuotaSpec` 分开，是因为资源预算不是公平名额。
    """

    caps: Dict[str, float]
    region_of_cell: Optional[Dict[Tuple[int, int], str]] = None
    n_resources: Optional[int] = None

    def validate(self) -> None:
        if not self.caps or any(float(v) < 0 for v in self.caps.values()):
            raise ValueError("resource capacities must be non-empty and non-negative")
        if self.region_of_cell is None and self.n_resources is None:
            raise ValueError("provide region_of_cell or n_resources")
        if self.n_resources is not None and self.n_resources < 1:
            raise ValueError("n_resources must be positive")

    @property
    def resources(self) -> Tuple[str, ...]:
        return tuple(self.caps)

    def cost(self, candidate: Candidate) -> Dict[str, float]:
        """返回候选路线对各资源的消耗；一格计一次，重复轨迹点不重复计。"""
        self.validate()
        out = {r: 0.0 for r in self.caps}
        for x, y in candidate.cells:
            if self.region_of_cell is not None:
                region = self.region_of_cell.get((x, y))
            else:
                region = str(int(x) % int(self.n_resources))
            if region in out:
                out[region] += 1.0
        return out


def multi_resource_screen(problem: SelectionProblem, spec: QuotaSpec,
                          budget: MultiResourceBudget,
                          group_of: Optional[Dict[str, object]] = None) -> dict:
    """多资源预算的保守筛查：逐组最低资源消耗是必要条件，不是充分条件。"""
    budget.validate()
    _, members = group_members(problem, spec, group_of)
    eligible = eligible_cost_map(problem)
    selected: Dict[str, Candidate] = {}
    for wid, cands in problem.by_worker.items():
        choices = [c for c in cands if problem.is_eligible(c)]
        if choices:
            selected[wid] = min(choices, key=lambda c: sum(budget.cost(c).values()))
    need = {r: 0.0 for r in budget.caps}
    deficits = {}
    for g in spec.groups:
        pool = sorted((selected[w] for w in members.get(g, []) if w in selected),
                      key=lambda c: sum(budget.cost(c).values()))
        k = spec.lower_of(g)
        if len(pool) < k:
            deficits[g] = k - len(pool)
            continue
        for c in pool[:k]:
            for r, value in budget.cost(c).items():
                need[r] += value
    resource_gaps = {r: max(0.0, need[r] - budget.caps[r]) for r in budget.caps}
    return {"necessary_only": True, "deficits": deficits,
            "need": need, "caps": dict(budget.caps), "resource_gaps": resource_gaps,
            "clearly_infeasible": bool(deficits or any(resource_gaps.values()))}


def _cheapest_candidate(problem: SelectionProblem, wid: str) -> Candidate:
    """该参与者最便宜的**合法**路线；无合法路线时返回其任意一条（仅用于报告消耗）。"""
    kind = problem.cfg.budget_kind
    cands = problem.by_worker.get(wid, [])
    legal = [c for c in cands if problem.is_eligible(c)]
    pool = legal or cands
    if not pool:
        raise KeyError(f"participant {wid!r} has no candidate route")
    return min(pool, key=lambda c: (1.0 if kind == "count" else float(c.steps)))


def eligible_cost_map(problem: SelectionProblem) -> Dict[str, float]:
    """每个**有合法路线**的参与者，其最便宜合法路线的成本（人数预算恒为 1）。

    可行性只与"能不能买到名额"有关，与覆盖无关，所以每人只取最便宜那条合法路线。
    """
    kind = problem.cfg.budget_kind
    out: Dict[str, float] = {}
    for wid, cands in problem.by_worker.items():
        best = None
        for c in cands:
            if not problem.is_eligible(c):
                continue
            unit = 1.0 if kind == "count" else float(c.steps)
            if best is None or unit < best:
                best = unit
        if best is not None:
            out[wid] = best
    return out


def groups_of(group_of: Dict[str, object], wid: str) -> Tuple[str, ...]:
    """参与者所属的全部群体标签。

    单一属性（`g(u)` 只取一个值）时各群体构成**划分**；可现实里一个人既是"低能力组"
    又是"某地区组"，此时群体**重叠**，`screen()` 的必要条件不再充分，
    必须靠精确搜索/MILP 判定——这正是 `diagnostics` 存在的理由。
    """
    g = group_of.get(wid)
    if g is None:
        return ()
    if isinstance(g, str):
        return (g,)
    return tuple(g)


def group_members(problem: SelectionProblem,
                  spec: QuotaSpec,
                  group_of: Optional[Dict[str, object]] = None
                  ) -> Tuple[Dict[str, object], Dict[str, List[str]]]:
    """返回 (wid -> 组标签, 组 -> 合法成员列表)。

    `group_of` 缺省时用 `groups.capability_groups`（与 GQC 同一口径）。
    未出现在 `group_of` 的参与者归入 ``"__ungrouped__"``，只影响报告、不进入配额。
    成员可同时出现在多个组（重叠分组）。
    """
    if group_of is None:
        from . import groups as G

        group_of = dict(G.capability_groups(problem))
    eligible = eligible_cost_map(problem)
    members: Dict[str, List[str]] = {}
    for wid in sorted(problem.by_worker):
        if wid not in eligible:
            continue
        gs = groups_of(group_of, wid) or ("__ungrouped__",)
        for g in gs:
            members.setdefault(g, []).append(wid)
    return dict(group_of), members


# --------------------------------------------------------------------- 快速筛查


@dataclass
class ScreenResult:
    """闭式必要条件检验结果。``reasons`` 为空只代表"未发现矛盾"，不代表可行。"""

    reasons: List[dict] = field(default_factory=list)
    deficit_by_group: Dict[str, int] = field(default_factory=dict)
    budget_need: Optional[float] = None
    budget: Optional[float] = None
    inconclusive: bool = False
    need_cost_is_lower_bound: bool = False
    #: 多资源预算下逐资源的最低消耗（`mbudget` 为 None 时为空）
    resource_need: Dict[str, float] = field(default_factory=dict)
    resource_gaps: Dict[str, float] = field(default_factory=dict)

    @property
    def clearly_infeasible(self) -> bool:
        return bool(self.reasons)

    @property
    def budget_gap(self) -> float:
        if self.budget_need is None or self.budget is None:
            return 0.0
        return max(0.0, self.budget_need - self.budget)


def screen(problem: SelectionProblem, spec: QuotaSpec,
           group_of: Optional[Dict[str, str]] = None) -> ScreenResult:
    """三个**必要条件**：组人数够不够、总名额是否超过合法人数、最低成本是否超预算。

    它们都只能证伪。通过筛查 ≠ 可行（组间名额与预算的组合仍可能矛盾），
    这正是必须再做精确判定的原因。
    """
    spec.validate()
    _, members = group_members(problem, spec, group_of)
    costs = eligible_cost_map(problem)
    res = ScreenResult(budget=problem.budget if problem.cfg.budget_kind != "count"
                       else problem.budget)

    # (1) 每组合法人数 < 下界
    for g in spec.groups:
        have = len(members.get(g, []))
        need = spec.lower_of(g)
        if need > have:
            res.deficit_by_group[g] = need - have
            res.reasons.append({
                "kind": "group_headcount",
                "group": g,
                "need": need,
                "have": have,
                "deficit": need - have,
                "hint": "该组合法候选人数不足以满足下界",
            })

    # (2) 所有下界之和超过合法人数
    total_need = spec.total_lower()
    total_have = sum(len(v) for g, v in members.items() if g in spec.groups)
    if total_need > total_have:
        res.reasons.append({
            "kind": "total_headcount",
            "need": total_need,
            "have": total_have,
            "deficit": total_need - total_have,
            "hint": "各群体下界之和超过合法候选总人数",
        })

    # (3) 每组取最便宜的合法路线，下界所需的最低总成本。
    #
    # **只有在群体构成划分（每人至多属于一个受约束组）时，各组最便宜之和才等于最低总成本**，
    # 从而是一个有效的必要条件。群体重叠时同一人可同时顶两个名额，逐组求和会**高估**
    # 真实最低成本，据此判"预算不足"可能误杀可行实例；此时只能退到
    # `max_g（组内最便宜的 L_g 条之和）` 这一仍然成立的必要条件。
    constrained_groups = set(spec.lower)
    if spec.upper:
        constrained_groups.update(spec.upper)
    overlap = any(len([g for g in groups_of(group_of, w) if g in constrained_groups]) > 1
                  for w in problem.by_worker)
    per_group = {}
    need_cost = 0.0
    max_group_cost = 0.0
    enough = True
    for g in spec.groups:
        need = spec.lower_of(g)
        if need <= 0:
            continue
        pool = sorted(costs[w] for w in members.get(g, []))
        if len(pool) < need:
            enough = False
            continue
        sub = sum(pool[:need])
        per_group[g] = round(sub, 3)
        need_cost += sub
        max_group_cost = max(max_group_cost, sub)
    res.need_cost_is_lower_bound = bool(overlap)
    res.budget_need = ((max_group_cost if overlap else need_cost) if enough else None)
    if spec.mbudget is None and enough and problem.budget is not None and res.budget_need > problem.budget + 1e-9:
        res.reasons.append({
            "kind": "budget",
            "need": round(float(res.budget_need), 3),
            "budget": float(problem.budget),
            "gap": round(float(res.budget_need) - float(problem.budget), 3),
            "per_group": per_group,
            "bound": "max_group" if overlap else "sum_groups",
            "hint": "满足各群体下界的最低成本超过预算"
                    + ("（重叠分组，此处为下界）" if overlap else ""),
        })

    # (4) 上界之和 < 下界之和（规格自相矛盾）
    if spec.upper is not None and spec.total_upper() < spec.total_lower() - 1e-9:
        res.reasons.append({
            "kind": "spec",
            "hint": "群体上界之和小于下界之和",
            "total_lower": spec.total_lower(),
            "total_upper": spec.total_upper(),
        })

    # (5) 多资源预算：每个资源各自的最低消耗是必要条件（划分时逐组求和仍精确）
    if spec.mbudget is not None:
        budget = spec.mbudget
        constrained = set(spec.lower)
        if spec.upper:
            constrained.update(spec.upper)
        overlap_multi = any(
            len([g for g in groups_of(group_of, w) if g in constrained]) > 1
            for w in problem.by_worker)
        need_r = {r: 0.0 for r in budget.caps}
        max_r = {r: 0.0 for r in budget.caps}
        for g in spec.groups:
            need = spec.lower_of(g)
            if need <= 0:
                continue
            pool = [w for w in members.get(g, []) if w in costs]
            if len(pool) < need:
                continue
            # 每个资源独立取"组内 L_g 个最小单路线消耗"——按资源分别取，不能拿
            # 总消耗最小的路线代替（那条路线可能在资源 r 上不是最省的）。
            sub = {}
            for r in budget.caps:
                vals = sorted(
                    min(budget.cost(c)[r] for c in problem.by_worker[w]
                        if problem.is_eligible(c))
                    for w in pool)
                sub[r] = sum(vals[:need])
            for r in budget.caps:
                need_r[r] += sub[r]
                max_r[r] = max(max_r[r], sub[r])
        use = max_r if overlap_multi else need_r
        res.resource_need = {r: round(v, 6) for r, v in use.items()}
        res.resource_gaps = {r: round(max(0.0, use[r] - float(budget.caps[r])), 6)
                             for r in budget.caps}
        if any(v > 0 for v in res.resource_gaps.values()):
            res.reasons.append({
                "kind": "resource",
                "gaps": res.resource_gaps,
                "need": res.resource_need,
                "caps": dict(budget.caps),
                "bound": "max_group" if overlap_multi else "sum_groups",
                "hint": "仍有资源的最低消耗超过容量（划分分组时该条件精确）",
            })

    res.inconclusive = not res.reasons
    return res


# --------------------------------------------------------------------- 与 GQC 对接


def spec_from_gqc(problem: SelectionProblem, params=None,
                  scheme: str = "value") -> Tuple[QuotaSpec, Dict[str, str], dict]:
    """把 GQC 的 `floor/ceil` 规格化成 `QuotaSpec`（便于在同一入口做硬约束判定）。

    返回 `(spec, group_of, meta)`；`meta` 里保留 `k0`、`kappa_eff`、`share` 供报告。
    """
    from . import groups as G
    from .solvers import gqc as GQC

    params = params or GQC.GQCParams(scheme=scheme)
    group_of = G.capability_groups(problem, scheme=params.scheme)
    share = G.group_shares(group_of)
    if not share:
        return QuotaSpec(name="gqc-empty"), group_of, {"k0": 0, "share": {}}
    k0 = GQC._estimate_k(problem, params)
    elems = problem.eligible
    floor_, ceil_, kappa_eff = GQC._effective_floors(
        problem, elems, group_of, share, k0, params)
    spec = QuotaSpec(lower=dict(floor_), upper=dict(ceil_),
                     name=f"gqc(kappa_eff={kappa_eff})")
    meta = {"k0": k0, "kappa_eff": kappa_eff,
            "share": {g: round(s, 4) for g, s in share.items()}}
    return spec, group_of, meta


# --------------------------------------------------------------------- 预算感知配额


def proportional_floors(share: Dict[str, float], k0: int,
                         kappa: float) -> Dict[str, int]:
    """比例下界 `⌊κ · share_g · k0⌋`（与 GQC 的定义一致，单独抽出便于复用）。"""
    out: Dict[str, int] = {}
    for g, s in share.items():
        v = kappa * float(s) * float(k0)
        out[g] = int(max(0, min(int(k0), int(v))))  # 向下取整，防浮点误差
    return out


def closed_form_feasible(problem: SelectionProblem, spec: QuotaSpec,
                         group_of: Optional[Dict[str, object]] = None) -> Tuple[bool, str]:
    """命题 1 的闭式判定（仅**划分**分组 + 单预算；多资源预算不支持）。

    返回 `(是否可行, 理由标签)`。与 `diagnose()` 不同，它是 `O(n log n)` 且不需要 MILP；
    重叠分组、多资源预算都会抛 `ValueError`，因为此时充分性不成立——这正是命题 2/3 的边界。
    """
    spec.validate()
    if spec.mbudget is not None:
        raise ValueError("closed_form_feasible 只适用于单预算；多资源请用 diagnose()")
    if group_of is None:
        group_of, _ = group_members(problem, spec)
    constrained = set(spec.lower)
    if spec.upper:
        constrained.update(spec.upper)
    for wid in problem.by_worker:
        if len([g for g in groups_of(group_of, wid) if g in constrained]) > 1:
            raise ValueError("closed_form_feasible 要求群体构成划分；重叠分组请用 diagnose()")

    costs = eligible_cost_map(problem)
    members: Dict[str, List[str]] = {}
    for wid in costs:
        for g in groups_of(group_of, wid):
            if g in constrained:
                members.setdefault(g, []).append(wid)

    need_cost = 0.0
    for g in spec.groups:
        L, U = spec.lower_of(g), spec.upper_of(g)
        if L > U:
            return False, f"infeasible:spec({g})"
        pool = sorted(costs[w] for w in members.get(g, []))
        if len(pool) < L:
            return False, f"infeasible:headcount({g})"
        need_cost += float(sum(pool[:L]))
    if problem.budget is not None and need_cost > float(problem.budget) + 1e-9:
        return False, "infeasible:budget"
    return True, "feasible"


def max_feasible_kappa(problem: SelectionProblem, group_of: Dict[str, object],
                       k0: int, share: Optional[Dict[str, float]] = None,
                       ) -> float:
    """预算能承受的**最大**比例紧度 `κ_eff`，在网格 `i/k0`（i=0..k0）上精确。

    下界 `⌊κ·s_g·k0⌋` 随 κ 非减，可行性对 κ 单调，故对网格点二分即可；
    返回 `i/k0`，满足 `closed_form_feasible(i/k0)=True` 且 `closed_form_feasible((i+1)/k0)=False`
    （或 i=k0 即 κ=1 也可行）。仅限**划分分组 + 单预算**。
    """
    if share is None:
        cnt: Dict[str, int] = {}
        for wid, g in group_of.items():
            gs = g if isinstance(g, (list, tuple)) else (g,)
            for gg in gs:
                cnt[gg] = cnt.get(gg, 0) + 1
        total = float(sum(cnt.values())) or 1.0
        share = {g: c / total for g, c in cnt.items()}

    def ok(grid_i: int) -> bool:
        spec = QuotaSpec(lower=proportional_floors(share, k0, grid_i / max(1, k0)))
        return closed_form_feasible(problem, spec, group_of)[0]

    if not ok(0):
        return 0.0
    if ok(k0):
        return 1.0
    lo, hi = 0, k0          # [lo, hi) 可行
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return round(lo / max(1, k0), 12)
