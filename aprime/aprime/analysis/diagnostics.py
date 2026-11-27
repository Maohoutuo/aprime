# -*- coding: utf-8 -*-
"""可行性诊断、配额冲突定位和最小松弛（研究计划任务二）。

本模块刻意把"快速筛查"和"精确判定"分开：``quota.screen`` 只能证明不可行，
而 ``diagnose`` 在小规模实例上枚举每人至多一条路线，给出可复核的联合约束结论。
它不优化覆盖；覆盖优化应在可行性确认后交给 GQC / A′ / ILP。
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..model import Candidate, SelectionProblem
from ..quota import QuotaSpec, eligible_cost_map, group_members, groups_of, screen


@dataclass
class FeasibilityResult:
    feasible: bool
    status: str
    selected: List[Candidate] = field(default_factory=list)
    cost: float = 0.0
    counts: Dict[str, int] = field(default_factory=dict)
    reasons: List[dict] = field(default_factory=list)
    screened: bool = False
    exact: bool = True
    relaxations: Optional[dict] = None

    def as_dict(self) -> dict:
        return {
            "feasible": self.feasible, "status": self.status,
            "selected": [c.wid for c in self.selected],
            "cost": round(self.cost, 6), "counts": dict(self.counts),
            "reasons": self.reasons, "screened": self.screened, "exact": self.exact,
            "relaxations": self.relaxations,
        }


def _unit(problem: SelectionProblem, c: Candidate) -> float:
    return 1.0 if problem.cfg.budget_kind == "count" else float(c.steps)


def _count(sel: Sequence[Candidate], group_of: Dict[str, object]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for c in sel:
        for g in groups_of(group_of, c.wid):
            out[g] = out.get(g, 0) + 1
    return out


def _quota_ok(sel: Sequence[Candidate], spec: QuotaSpec,
              group_of: Dict[str, object]) -> bool:
    cnt = _count(sel, group_of)
    return all(cnt.get(g, 0) >= spec.lower_of(g) and
               cnt.get(g, 0) <= spec.upper_of(g) for g in spec.groups)


def _workers(problem: SelectionProblem, candidates: Sequence[Candidate]) -> List[List[Candidate]]:
    by: Dict[str, List[Candidate]] = {}
    for c in candidates:
        by.setdefault(c.wid, []).append(c)
    # None is the explicit "do not select this worker" choice.
    return [[None] + sorted(cs, key=lambda c: (_unit(problem, c), c.wid, c.steps))
            for _w, cs in sorted(by.items())]


def enum_nodes(problem: SelectionProblem, candidates: Sequence[Candidate]) -> int:
    """枚举规模估计：每人（不选 + 各路线）的笛卡尔积。"""
    n = 1
    for cs in _workers(problem, candidates):
        n *= len(cs)
        if n > 10 ** 12:
            break
    return n


def _search(problem: SelectionProblem, spec: QuotaSpec,
            group_of: Dict[str, object], candidates: Sequence[Candidate],
            budget: float, lower: Optional[Dict[str, int]] = None,
            require_eligible: bool = True,
            objective=None) -> Optional[List[Candidate]]:
    """精确搜索；objective(sel) 越小越优。默认返回第一组可行解。

    带三重剪枝：预算、组上界、以及"剩余参与人已不可能补齐下界"。`group_of` 允许
    一个参与者属于多个组（重叠分组），此时"每组合计人数够"不再充分，必须逐点枚举。
    若 `spec.mbudget` 非空，则按**各资源容量**判定可行性（标量预算被忽略）。
    """
    lower = spec.lower if lower is None else lower
    workers = _workers(problem, candidates)
    groups = list(spec.groups)
    n = len(workers)
    mb = spec.mbudget
    caps = dict(mb.caps) if mb is not None else {}
    usage = (lambda c: mb.cost(c)) if mb is not None else None

    # rem_cnt[i][g]: 从第 i 个人到最后，最多还能贡献多少个 g 组名额
    rem_cnt: List[Dict[str, int]] = [{} for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        cur = dict(rem_cnt[i + 1])
        seen: set = set()
        for c in workers[i][1:]:
            if c is not None and require_eligible and not problem.is_eligible(c):
                continue
            if c is None or c.wid in seen:
                continue
            seen.add(c.wid)
            for g in groups_of(group_of, c.wid):
                cur[g] = cur.get(g, 0) + 1
        rem_cnt[i] = cur

    best = None
    best_key = None
    chosen: List[Candidate] = []
    cnt: Dict[str, int] = {g: 0 for g in groups}
    used_r: Dict[str, float] = {r: 0.0 for r in caps}

    def rec(i: int, cost: float) -> None:
        nonlocal best, best_key
        if cost > budget + 1e-9:
            return
        # 上界：已超额，后面只会更多
        if any(cnt.get(g, 0) > spec.upper_of(g) for g in groups):
            return
        # 资源容量：任一资源已超额即剪枝
        if usage is not None and any(used_r[r] > caps[r] + 1e-9 for r in caps):
            return
        # 下界：剩下的名额不够补
        if any(lower.get(g, 0) - cnt.get(g, 0) > rem_cnt[i].get(g, 0) for g in groups):
            return
        if i == n:
            if any(cnt.get(g, 0) < lower.get(g, 0) for g in groups):
                return
            key = objective(chosen) if objective else 0
            if best is None or key < best_key:
                best, best_key = list(chosen), key
            return
        for c in workers[i]:
            if c is not None and require_eligible and not problem.is_eligible(c):
                continue
            if c is None:
                rec(i + 1, cost)
                continue
            gs = groups_of(group_of, c.wid)
            vec = usage(c) if usage is not None else {}
            chosen.append(c)
            for g in gs:
                cnt[g] = cnt.get(g, 0) + 1
            for r, v in vec.items():
                used_r[r] = used_r.get(r, 0.0) + v
            rec(i + 1, cost + _unit(problem, c))
            for r, v in vec.items():
                used_r[r] = used_r.get(r, 0.0) - v
            for g in gs:
                cnt[g] -= 1
            chosen.pop()

    rec(0, 0.0)
    return best


def diagnose(problem: SelectionProblem, spec: QuotaSpec,
             group_of: Optional[Dict[str, str]] = None,
             max_nodes: int = 200_000, explain: bool = True) -> FeasibilityResult:
    """先运行必要条件筛查，再精确判定；不可行时给出按维度拆分的最小松弛建议。

    小实例用枚举（指数时间、可手算复核），大实例用 MILP；两者在可枚举规模上
    由 `experiments/run_feasibility_diagnostics.py` 逐例对照。
    """
    spec.validate()
    if group_of is None:
        group_of, _ = group_members(problem, spec)
    scr = screen(problem, spec, group_of)
    if scr.clearly_infeasible:
        res = FeasibilityResult(False, "infeasible:screen", reasons=list(scr.reasons),
                                screened=True, exact=False)
        if explain:
            res.relaxations = _relaxation_suite(problem, spec, group_of, max_nodes)
        return res

    if enum_nodes(problem, problem.eligible) <= max_nodes:
        cap = float("inf") if spec.mbudget is not None else problem.budget
        sel = _search(problem, spec, group_of, problem.eligible, cap)
        backend = "enum"
    else:
        from . import feasibility_ilp as F

        out = F.feasible(problem, spec, group_of)
        sel = out.selected if out.feasible else None
        backend = "ilp"

    if sel is None:
        res = FeasibilityResult(False, "infeasible:joint", screened=True, exact=True,
                                reasons=[{"kind": "joint", "backend": backend,
                                          "hint": "必要条件均满足，但配额与预算不可同时满足"}])
        if explain:
            res.relaxations = _relaxation_suite(problem, spec, group_of, max_nodes)
            res.reasons = res.reasons + _attribution(res.relaxations, spec)
        return res
    return FeasibilityResult(True, "feasible", selected=sel,
                             cost=problem.cost(sel), counts=_count(sel, group_of),
                             screened=True, exact=True)


def _relaxation_suite(problem: SelectionProblem, spec: QuotaSpec,
                      group_of: Dict[str, str], max_nodes: int) -> dict:
    """选择枚举或 MILP 后端，返回同一结构的 {budget, threshold, quota} 松弛结果。"""
    if enum_nodes(problem, problem.candidates) <= max_nodes:
        return dict(minimum_relaxation(problem, spec, group_of, max_nodes),
                    backend="enum")
    from . import feasibility_ilp as F

    return {"status": "ok", "backend": "ilp",
            "budget": F.min_budget_increase(problem, spec, group_of),
            "threshold": F.min_threshold_drop(problem, spec, group_of),
            "quota": F.min_quota_relaxation(problem, spec, group_of)}


def _attribution(relax: dict, spec: QuotaSpec) -> List[dict]:
    """把三个最小松弛翻译成"哪一类约束要动、动多少"的可读冲突说明。"""
    out: List[dict] = []
    budget = relax.get("budget") or {}
    if budget.get("kind") == "resource":
        if budget.get("total_increase") is not None:
            out.append({"kind": "relax:resource",
                        "total_increase": budget["total_increase"],
                        "by_resource": budget.get("increase_by_resource", {}),
                        "hint": "为对应资源扩容即可恢复可行（按资源给出最少增量）"})
    elif budget.get("increase") is not None:
        out.append({"kind": "relax:budget", "increase": budget["increase"],
                    "hint": "仅增加预算即可恢复可行"})
    threshold = relax.get("threshold") or {}
    if threshold.get("increase"):
        out.append({"kind": "relax:threshold", "decrease": threshold["increase"],
                    "hint": "统一下调满意度阈值即可恢复可行"})
    quota = relax.get("quota") or {}
    if quota.get("total_reduction"):
        out.append({"kind": "relax:quota",
                    "total_reduction": quota["total_reduction"],
                    "by_group": quota.get("reduction_by_group", {}),
                    "hint": "降低群体下界即可恢复可行（这些组的名额无法被同时满足）"})
    if not out:
        out.append({"kind": "infeasible:no-single-dimension-fix",
                    "hint": "任一单维度松弛都不足以恢复可行，需同时调整多个约束"})
    return out


def _relaxation_candidates(problem: SelectionProblem, spec: QuotaSpec,
                           group_of: Dict[str, str]) -> List[Candidate]:
    """候选路线不做当前阈值过滤，用于寻找阈值放宽后的最优证据。"""
    return list(problem.candidates)


def minimum_relaxation(problem: SelectionProblem, spec: QuotaSpec,
                       group_of: Optional[Dict[str, str]] = None,
                       max_nodes: int = 200_000) -> dict:
    """分别计算三种**单一维度**最小松弛，不把元、满意度和名额直接相加。

    返回：
    * ``budget``：保持当前满意度和配额，恢复可行所需的最小新增预算；
    * ``threshold``：保持当前预算和配额，统一降低绝对/相对阈值所需的最小幅度；
    * ``quota``：保持当前预算和满意度，降低群体下界的最小总人数；

    所有结果在小实例上通过枚举得到，因而可以作为 ILP/启发式诊断的 oracle。
    """
    if group_of is None:
        group_of, _ = group_members(problem, spec)
    if enum_nodes(problem, problem.candidates) > max_nodes:
        return {"status": "unknown:too-large-for-exact", "budget": None,
                "threshold": None, "quota": None}

    # A. 预算松弛：当前合法候选中满足配额的最小成本。
    mb = spec.mbudget
    if mb is None:
        cur = _search(problem, spec, group_of, problem.eligible,
                      float("inf"), objective=lambda sel: (problem.cost(sel), len(sel)))
        budget_result = None
        if cur is not None:
            need = problem.cost(cur)
            budget_result = {"min_budget": round(need, 6),
                             "increase": round(max(0.0, need - problem.budget), 6),
                             "selected": [c.wid for c in cur]}
    else:
        caps = dict(mb.caps)

        def excess(sel: Sequence[Candidate]):
            used = {r: 0.0 for r in caps}
            for c in sel:
                for r, v in mb.cost(c).items():
                    used[r] = used.get(r, 0.0) + v
            gaps = {r: max(0.0, used[r] - float(caps[r])) for r in caps}
            return (sum(gaps.values()), max(gaps.values(), default=0.0))

        cur = _search(problem, spec, group_of, problem.eligible,
                      float("inf"), objective=excess)
        budget_result = None
        if cur is not None:
            used = {r: 0.0 for r in caps}
            for c in cur:
                for r, v in mb.cost(c).items():
                    used[r] = used.get(r, 0.0) + v
            per = {r: round(max(0.0, used[r] - float(caps[r])), 6) for r in caps}
            budget_result = {"kind": "resource",
                             "total_increase": round(sum(per.values()), 6),
                             "increase_by_resource": per,
                             "selected": [c.wid for c in cur]}

    # B. 阈值松弛：枚举全候选，最小化统一所需松弛量.
    def threshold_delta(sel: Sequence[Candidate]) -> float:
        if not sel:
            return 0.0
        vals = []
        for c in sel:
            # Problem.theta_of is already in the active absolute/relative scale;
            # for relative mode compare against the same stored candidate scale.
            vals.append(float(problem.theta_of(c.wid)) - float(c.sat))
        return max(0.0, max(vals))

    thr_sel = _search(problem, spec, group_of, _relaxation_candidates(problem, spec, group_of),
                      float("inf") if mb is not None else problem.budget,
                      require_eligible=False, objective=threshold_delta)
    threshold_result = None
    if thr_sel is not None:
        threshold_result = {"increase": round(threshold_delta(thr_sel), 6),
                            "selected": [c.wid for c in thr_sel],
                            "interpretation": "统一降低当前阈值；relative 模式按当前阈值尺度计算"}

    # C. Quota relaxation: minimize total lower-bound reduction, then max reduction.
    def quota_key(sel: Sequence[Candidate]):
        cnt = _count(sel, group_of)
        reductions = {g: max(0, spec.lower_of(g) - cnt.get(g, 0)) for g in spec.groups}
        return (sum(reductions.values()), max(reductions.values(), default=0),
                -len(sel))

    quota_sel = _search(problem, spec, group_of, problem.eligible,
                        float("inf") if mb is not None else problem.budget,
                        lower={}, objective=quota_key)
    quota_result = None
    if quota_sel is not None:
        cnt = _count(quota_sel, group_of)
        reductions = {g: max(0, spec.lower_of(g) - cnt.get(g, 0)) for g in spec.groups}
        quota_result = {"total_reduction": sum(reductions.values()),
                        "max_reduction": max(reductions.values(), default=0),
                        "reduction_by_group": reductions,
                        "selected": [c.wid for c in quota_sel]}

    return {"status": "ok", "budget": budget_result,
            "threshold": threshold_result, "quota": quota_result}
