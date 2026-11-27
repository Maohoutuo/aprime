# -*- coding: utf-8 -*-
"""重叠群体下的近似可行性/最小成本选择。

这里的输入是路线级候选与重叠标签：一个参与者可以同时属于多个受约束群体。
算法不声称给出无条件常数近似保证；它返回一个可复核的贪心解、未满足缺口、
以及基于各组独立最低成本的下界。后者在重叠结构下仍是合法下界，但一般不充分。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..model import Candidate, SelectionProblem
from ..quota import QuotaSpec, groups_of


@dataclass
class OverlapApproxResult:
    selected: List[Candidate] = field(default_factory=list)
    feasible: bool = False
    cost: float = 0.0
    counts: Dict[str, int] = field(default_factory=dict)
    deficits: Dict[str, int] = field(default_factory=dict)
    lower_bound: float = 0.0
    iterations: int = 0

    @property
    def ratio_to_lower_bound(self) -> Optional[float]:
        if not self.feasible or self.lower_bound <= 0:
            return None
        return self.cost / self.lower_bound


def _unit(problem: SelectionProblem, c: Candidate) -> float:
    return 1.0 if problem.cfg.budget_kind == "count" else float(c.steps)


def _counts(sel: Sequence[Candidate], group_of: Dict[str, object],
            groups: Sequence[str]) -> Dict[str, int]:
    out = {g: 0 for g in groups}
    for c in sel:
        for g in groups_of(group_of, c.wid):
            if g in out:
                out[g] += 1
    return out


def _group_lower_bound(problem: SelectionProblem, spec: QuotaSpec,
                       group_of: Dict[str, object],
                       candidates: Sequence[Candidate]) -> float:
    """重叠结构下仍有效的下界：每组 L 条最便宜合法路线之和的最大值。

    每个参与者只取一条最便宜路线，避免路线重复；重叠时逐组求和会重复
    计数，取 max 才是安全下界。
    """
    cheapest: Dict[str, float] = {}
    for c in candidates:
        if problem.is_eligible(c):
            cost = _unit(problem, c)
            if c.wid not in cheapest or cost < cheapest[c.wid]:
                cheapest[c.wid] = cost
    best = 0.0
    for g in spec.groups:
        costs = sorted(cheapest[w] for w in cheapest
                       if g in groups_of(group_of, w))
        L = spec.lower_of(g)
        if len(costs) < L:
            return float("inf")
        best = max(best, sum(costs[:L]))
    return best


def greedy_overlap_cover(problem: SelectionProblem, spec: QuotaSpec,
                          group_of: Dict[str, object],
                          candidates: Optional[Sequence[Candidate]] = None) -> OverlapApproxResult:
    """Greedy submodular set cover for overlapping lower quotas.

    Define ``f(S)=sum_g min(L_g, |S∩g|)``. This is monotone submodular, with
    integer target ``Q=sum_g L_g``. Each worker is an item with the cost of its
    cheapest eligible route; route identity does not change group membership.
    Repeatedly select the remaining worker maximizing marginal ``f`` gain / cost.

    For nonnegative costs, lower-bound-only quotas, and a coverable target, the
    standard submodular set-cover greedy bound applies: cost is at most
    ``1 + ln(Q)`` times optimum (Wolsey's bound). This is logarithmic, not a
    constant independent of Q. The algorithm reports unfilled deficits if no
    remaining item can increase ``f``. It does not solve upper-bound variants.
    """
    spec.validate()
    if spec.upper is not None:
        raise ValueError("overlap greedy supports lower quotas only; upper bounds are unsupported")
    if spec.mbudget is not None:
        raise ValueError("overlap greedy supports a single nonnegative route cost only")
    groups = list(spec.groups)
    pool = [c for c in (candidates if candidates is not None else problem.candidates)
            if problem.is_eligible(c)]
    by_worker: Dict[str, List[Candidate]] = {}
    for c in pool:
        by_worker.setdefault(c.wid, []).append(c)
    # Route identity does not affect quota utility: retain each worker's cheapest
    # eligible route, which weakly dominates the other routes for this objective.
    items = {
        wid: min(options, key=lambda c: (_unit(problem, c), c.steps, c.tag))
        for wid, options in by_worker.items()
    }

    chosen: Dict[str, Candidate] = {}
    counts = {g: 0 for g in groups}
    iterations = 0

    def gain(c: Candidate) -> int:
        return sum(max(0, spec.lower_of(g) - counts.get(g, 0))
                   for g in groups_of(group_of, c.wid))

    while True:
        best = None
        best_key = None
        for wid, c in sorted(items.items()):
            if wid in chosen:
                continue
            g = gain(c)
            if g <= 0:
                continue
            cost = _unit(problem, c)
            key = (g / max(cost, 1e-12), g, -cost, wid, c.tag)
            if best_key is None or key > best_key:
                best_key, best = key, c
        if best is None:
            break
        chosen[best.wid] = best
        for g in groups_of(group_of, best.wid):
            if g in counts:
                counts[g] += 1
        iterations += 1

    selected = sorted(chosen.values(), key=lambda c: c.wid)
    cost = sum(_unit(problem, c) for c in selected)
    deficits = {g: max(0, spec.lower_of(g) - counts.get(g, 0))
                for g in groups if counts.get(g, 0) < spec.lower_of(g)}
    upper_ok = all(counts.get(g, 0) <= spec.upper_of(g) for g in groups)
    budget_ok = problem.budget is None or cost <= float(problem.budget) + 1e-9
    feasible = not deficits and upper_ok and budget_ok
    return OverlapApproxResult(
        selected=selected, feasible=feasible, cost=cost, counts=counts,
        deficits=deficits,
        lower_bound=_group_lower_bound(problem, spec, group_of, pool),
        iterations=iterations,
    )


def exact_min_cost(problem: SelectionProblem, spec: QuotaSpec,
                   group_of: Dict[str, object],
                   candidates: Optional[Sequence[Candidate]] = None):
    """精确最小成本（MILP）：在每人至多一条路线的约束下，最小化选中路线的
    总成本并满足全部群体下界/上界。用作**经验近似比**的 OPT 基准。

    路线身份不影响配额效用，故每人只保留最便宜的合法路线即可（对最小成本
    目标是弱支配的），这让 MILP 的规模等于参与者数而不是候选数。

    返回 `(feasible, cost, selected_wids)`；无解时 `(False, None, [])`。
    """
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    spec.validate()
    groups = list(spec.groups)
    pool = [c for c in (candidates if candidates is not None else problem.candidates)
            if problem.is_eligible(c)]
    by_worker: Dict[str, List[Candidate]] = {}
    for c in pool:
        by_worker.setdefault(c.wid, []).append(c)
    items = {wid: min(options, key=lambda c: (_unit(problem, c), c.steps, c.tag))
             for wid, options in by_worker.items()}
    wids = sorted(items)
    if not wids:
        feasible_empty = all(spec.lower_of(g) <= 0 for g in groups)
        return bool(feasible_empty), (0.0 if feasible_empty else None), []

    n = len(wids)
    idx = {w: i for i, w in enumerate(wids)}
    c_obj = np.array([_unit(problem, items[w]) for w in wids], dtype=float)

    rows, lo, hi = [], [], []
    for g in groups:
        row = np.zeros(n)
        for w in wids:
            if g in groups_of(group_of, w):
                row[idx[w]] = 1.0
        Lg = spec.lower_of(g)
        if Lg > 0:
            rows.append(row.copy())
            lo.append(float(Lg))
            hi.append(np.inf)
        cap = spec.upper_of(g)
        if np.isfinite(cap):
            rows.append(row.copy())
            lo.append(-np.inf)
            hi.append(float(cap))

    if not rows:
        return True, 0.0, []

    A = np.vstack(rows)
    res = milp(c=c_obj,
               constraints=[LinearConstraint(A, np.array(lo), np.array(hi))],
               integrality=np.ones(n),
               bounds=Bounds(np.zeros(n), np.ones(n)),
               options={"presolve": True})
    if not res.success:
        return False, None, []
    picked = [wids[i] for i in range(n) if res.x[i] > 0.5]
    return True, float(res.fun), picked
