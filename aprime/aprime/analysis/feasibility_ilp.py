# -*- coding: utf-8 -*-
"""配额约束下的可行性判定与最小松弛（MILP 版，任务二的"可复核证书"骨架）。

与 `diagnostics.py` 的分工：那里是**小实例枚举 oracle**（指数时间、可当基准），
这里是**多项式输入规模就能跑的精确求解器**，两者在可枚举实例上必须给出相同结论
（`experiments/run_feasibility_diagnostics.py` 逐例核对）。

建模是**路线级**的（每人可选多条候选路线，至多选一条）：

    y_{u,r} ∈ {0,1}                是否让参与者 u 走路线 r
    Σ_r y_{u,r} ≤ 1                每人至多一条
    Σ_{u∈g,r} y_{u,r} + s_g ≥ L_g  群体下界（s_g 为松弛量）
    Σ_{u∈g,r} y_{u,r} ≤ U_g        群体上界
    Σ_{u,r} c_{u,r} y_{u,r} ≤ B    单预算（或）逐资源 Σ u_{r,ρ} y ≤ C_ρ

路线级变量是必要的：多资源预算下，"总消耗最小"的路线未必是"某个资源最省"的路线，
若每人事先只保留一条代表路线，会把可行实例误判为不可行。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from ..model import Candidate, SelectionProblem
from ..quota import QuotaSpec, group_members, groups_of


@dataclass
class ILPResult:
    feasible: bool
    status: str
    selected: List[Candidate] = field(default_factory=list)
    cost: float = 0.0
    objective: Optional[float] = None
    relax: Dict[str, int] = field(default_factory=dict)
    theta: Optional[float] = None

    @property
    def wids(self) -> List[str]:
        return [c.wid for c in self.selected]


def _unit(problem: SelectionProblem, c: Candidate) -> float:
    return 1.0 if problem.cfg.budget_kind == "count" else float(c.steps)


def _items(problem: SelectionProblem, theta: Optional[float] = None) -> List[Candidate]:
    """所有（阈值过滤后的）候选路线，按 (参与者, 成本, 步数) 排序保证可复现。"""
    out: List[Candidate] = []
    for _wid, cands in sorted(problem.by_worker.items()):
        for c in cands:
            ok = problem.is_eligible(c) if theta is None else (c.sat >= theta - 1e-12)
            if ok:
                out.append(c)
    out.sort(key=lambda c: (c.wid, _unit(problem, c), len(c.path)))
    return out


def _solve(problem: SelectionProblem, spec: QuotaSpec,
           group_of: Optional[Dict[str, object]] = None,
           objective: str = "zero",
           weights: Optional[Dict[str, float]] = None,
           relaxed_lower: bool = False,
           use_budget: bool = True,
           theta: Optional[float] = None) -> ILPResult:
    """objective ∈ {"zero", "cost", "relax"}。`relaxed_lower=True` 时允许降低下界。"""
    spec.validate()
    if group_of is None:
        group_of, _ = group_members(problem, spec)
    items = _items(problem, theta)
    groups = list(spec.groups)
    n_i = len(items)
    n_r = len(groups) if relaxed_lower else 0
    n_var = n_i + n_r
    if n_var == 0:
        feasible_empty = all(spec.lower_of(g) <= 0 for g in groups)
        return ILPResult(bool(feasible_empty),
                         "feasible" if feasible_empty else "infeasible:no-eligible",
                         selected=[], cost=0.0,
                         objective=0.0 if feasible_empty else None,
                         relax=({g: spec.lower_of(g) for g in groups}
                                if relaxed_lower else {}))
    ridx = {g: n_i + i for i, g in enumerate(groups)}

    c_obj = np.zeros(n_var)
    if objective == "cost":
        for i, it in enumerate(items):
            c_obj[i] = _unit(problem, it)
    elif objective == "relax":
        w = weights or {}
        for g in groups:
            c_obj[ridx[g]] = float(w.get(g, 1.0))

    rows: List[np.ndarray] = []
    lo: List[float] = []
    hi: List[float] = []

    # (1) 每人至多一条路线
    by_worker: Dict[str, List[int]] = {}
    for i, it in enumerate(items):
        by_worker.setdefault(it.wid, []).append(i)
    for wid, idxs in by_worker.items():
        if len(idxs) <= 1:
            continue
        row = np.zeros(n_var)
        row[idxs] = 1.0
        rows.append(row)
        lo.append(-np.inf)
        hi.append(1.0)

    # (2) 群体名额
    for g in groups:
        row = np.zeros(n_var)
        for i, it in enumerate(items):
            if g in groups_of(group_of, it.wid):
                row[i] = 1.0
        need = spec.lower_of(g)
        if relaxed_lower:
            r = row.copy()
            r[ridx[g]] = 1.0
            rows.append(r)
            lo.append(float(need))
            hi.append(np.inf)
        elif need > 0:
            rows.append(row.copy())
            lo.append(float(need))
            hi.append(np.inf)
        cap = spec.upper_of(g)
        if np.isfinite(cap):
            rows.append(row.copy())
            lo.append(-np.inf)
            hi.append(float(cap))

    # (3) 预算：多资源逐资源约束；否则单预算
    if use_budget and spec.mbudget is not None:
        for res, cap in spec.mbudget.caps.items():
            row = np.zeros(n_var)
            for i, it in enumerate(items):
                row[i] = float(spec.mbudget.cost(it).get(res, 0.0))
            rows.append(row)
            lo.append(-np.inf)
            hi.append(float(cap))
    elif use_budget:
        row = np.zeros(n_var)
        for i, it in enumerate(items):
            row[i] = _unit(problem, it)
        rows.append(row)
        lo.append(-np.inf)
        hi.append(float(problem.budget))

    A = np.vstack(rows) if rows else np.zeros((0, n_var))
    constraints = [LinearConstraint(A, np.array(lo), np.array(hi))] if rows else []
    lower_bounds = np.zeros(n_var)
    upper_bounds = np.ones(n_var)
    for g in groups:
        if relaxed_lower:
            upper_bounds[ridx[g]] = float(spec.lower_of(g))

    res = milp(c=c_obj, constraints=constraints, integrality=np.ones(n_var),
               bounds=Bounds(lower_bounds, upper_bounds),
               options={"presolve": True})
    if not res.success:
        return ILPResult(False, f"infeasible:{res.message}")

    sel: List[Candidate] = []
    cost = 0.0
    for i, it in enumerate(items):
        if res.x[i] > 0.5:
            sel.append(it)
            cost += _unit(problem, it)
    relax = {g: int(round(res.x[ridx[g]])) for g in groups} if relaxed_lower else {}
    return ILPResult(True, "feasible", sorted(sel, key=lambda c: c.wid),
                     cost=cost, objective=float(res.fun), relax=relax, theta=theta)


def feasible(problem: SelectionProblem, spec: QuotaSpec,
             group_of: Optional[Dict[str, object]] = None) -> ILPResult:
    return _solve(problem, spec, group_of, objective="zero")


def min_budget_increase(problem: SelectionProblem, spec: QuotaSpec,
                        group_of: Optional[Dict[str, object]] = None) -> dict:
    """保持阈值与配额，恢复可行所需的最小新增预算（含所选参与者，便于复核）。

    `spec.mbudget` 给定时转为**资源扩容**：最小化总扩容 Σ_ρ s_ρ。
    """
    if spec.mbudget is not None:
        return min_capacity_increase(problem, spec, group_of)
    res = _solve(problem, spec, group_of, objective="cost", use_budget=False)
    if not res.feasible:
        return {"status": "infeasible:quota", "increase": None, "selected": []}
    inc = max(0.0, res.cost - float(problem.budget))
    return {"status": "ok", "min_budget": round(res.cost, 6),
            "increase": round(inc, 6), "selected": res.wids}


def min_capacity_increase(problem: SelectionProblem, spec: QuotaSpec,
                          group_of: Optional[Dict[str, object]] = None) -> dict:
    """多资源预算：恢复可行所需的最小资源扩容（向量），目标为总扩容最小。"""
    mb = spec.mbudget
    assert mb is not None
    spec.validate()
    if group_of is None:
        group_of, _ = group_members(problem, spec)
    items = _items(problem)
    groups = list(spec.groups)
    resources = list(mb.caps)
    n_i = len(items)
    n_s = len(resources)
    n_var = n_i + n_s
    if n_i == 0:
        return {"status": "infeasible:no-eligible", "increase": None}
    sidx = {r: n_i + i for i, r in enumerate(resources)}
    c_obj = np.zeros(n_var)
    for r in resources:
        c_obj[sidx[r]] = 1.0
    rows: List[np.ndarray] = []
    lo: List[float] = []
    hi: List[float] = []
    by_worker: Dict[str, List[int]] = {}
    for i, it in enumerate(items):
        by_worker.setdefault(it.wid, []).append(i)
    for idxs in by_worker.values():
        if len(idxs) <= 1:
            continue
        row = np.zeros(n_var)
        row[idxs] = 1.0
        rows.append(row)
        lo.append(-np.inf)
        hi.append(1.0)
    for g in groups:
        need = spec.lower_of(g)
        if need <= 0:
            continue
        row = np.zeros(n_var)
        for i, it in enumerate(items):
            if g in groups_of(group_of, it.wid):
                row[i] = 1.0
        rows.append(row)
        lo.append(float(need))
        hi.append(np.inf)
    for res in resources:
        row = np.zeros(n_var)
        for i, it in enumerate(items):
            row[i] = float(mb.cost(it).get(res, 0.0))
        row[sidx[res]] = -1.0
        rows.append(row)
        lo.append(-np.inf)
        hi.append(float(mb.caps[res]))
    A = np.vstack(rows)
    res_obj = milp(c=c_obj,
                   constraints=[LinearConstraint(A, np.array(lo), np.array(hi))],
                   integrality=np.ones(n_var),
                   bounds=Bounds(np.zeros(n_var), np.concatenate(
                       [np.ones(n_i), np.full(n_s, np.inf)])),
                   options={"presolve": True})
    if not res_obj.success:
        return {"status": "infeasible:quota", "increase": None}
    inc = {r: round(max(0.0, float(res_obj.x[sidx[r]])), 6) for r in resources}
    sel = [it.wid for i, it in enumerate(items) if res_obj.x[i] > 0.5]
    return {"status": "ok", "kind": "resource",
            "total_increase": round(sum(inc.values()), 6),
            "increase_by_resource": inc, "selected": sel}


def min_quota_relaxation(problem: SelectionProblem, spec: QuotaSpec,
                         group_of: Optional[Dict[str, object]] = None,
                         weights: Optional[Dict[str, float]] = None) -> dict:
    """保持阈值与预算，求最小总下界削减量；`weights` 可对不同群体加权。"""
    res = _solve(problem, spec, group_of, objective="relax", weights=weights,
                 relaxed_lower=True)
    if not res.feasible:
        return {"status": "infeasible:budget", "total_reduction": None}
    red = {g: v for g, v in res.relax.items() if v > 0}
    return {"status": "ok", "total_reduction": int(sum(red.values())),
            "reduction_by_group": red, "selected": res.wids,
            "objective": round(res.objective, 6)}


def min_threshold_drop(problem: SelectionProblem, spec: QuotaSpec,
                       group_of: Optional[Dict[str, object]] = None,
                       max_steps: int = 40) -> dict:
    """保持预算与配额，求统一放宽阈值的最小幅度。

    只对 **absolute 且全局统一** 的 θ 口径有意义：此时"合法路线集合"随 θ 单调收缩，
    可行性对 θ 单调，故可在候选满意度值上二分，得到精确最小值。
    relative 或逐人阈值会让 θ 的物理含义不再统一，直接报不支持而不是给近似答案。
    """
    if problem.cfg.theta_mode != "absolute" or problem.cfg.per_worker_theta:
        return {"status": "unsupported:non-uniform-theta", "increase": None}

    cur = float(problem.cfg.theta)
    grid = {cur}
    for c in problem.candidates:
        if c.sat <= cur:
            grid.add(float(c.sat))
    grid = sorted(grid)
    res = _solve(problem, spec, group_of, objective="zero", theta=cur)
    if res.feasible:
        return {"status": "ok", "increase": 0.0, "theta_star": cur,
                "selected": res.wids}
    lo, hi = 0, len(grid) - 1
    best: Optional[ILPResult] = None
    while lo <= hi:
        mid = (lo + hi) // 2
        trial = _solve(problem, spec, group_of, objective="zero", theta=grid[mid])
        if trial.feasible:
            best = trial
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        return {"status": "infeasible:quota", "increase": None,
                "hint": "即使阈值降到候选最低满意度，配额仍不可满足"}
    return {"status": "ok", "increase": round(cur - float(best.theta), 6),
            "theta_star": float(best.theta), "selected": best.wids}
