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


def greedy_bounded_overlap_cover(problem: SelectionProblem, spec: QuotaSpec,
                                  group_of: Dict[str, object],
                                  candidates: Optional[Sequence[Candidate]] = None) -> OverlapApproxResult:
    """有界重叠下的 H_Δ 贪心（重叠分组的受限子类，适用于新理论贡献）。

    假设：
    1. 所有群体下界为 1（单位覆盖需求）；
    2. 每个参与者最多属于 Δ 个受约束群体（集合大小 ≤ Δ）；
    3. 单预算、每人至多一条路线、下界为 1，无上界/多资源约束。

    此时问题等价于每个集合大小不超过 Δ 的加权集合覆盖（参与者是集合、
    群体是元素）。标准贪心（最大化边际覆盖/成本）给出与 OPT 的
    H_Δ = 1 + 1/2 + ... + 1/Δ 比例近似，这是与 Q 无关的常数界（Δ
    被固定）。若 Δ=1，则等价于划分结构，可闭式判定；若 Δ 增长，
    退化回一般集合覆盖，逼近对数行为。

    不支持上界、多资源预算；若 Delta 超过实际最大重叠度，使用实际
    最大重叠度计算理论界。
    """
    spec.validate()
    if spec.upper is not None:
        raise ValueError("bounded overlap greedy supports lower quotas only")
    if spec.mbudget is not None:
        raise ValueError("bounded overlap greedy supports a single nonnegative route cost only")
    groups = list(spec.groups)
    if any(spec.lower_of(g) != 1 for g in groups):
        raise ValueError("bounded overlap greedy currently assumes unit lower bound L_g=1")

    pool = [c for c in (candidates if candidates is not None else problem.candidates)
            if problem.is_eligible(c)]
    by_worker: Dict[str, List[Candidate]] = {}
    for c in pool:
        by_worker.setdefault(c.wid, []).append(c)
    items = {
        wid: min(options, key=lambda c: (_unit(problem, c), c.steps, c.tag))
        for wid, options in by_worker.items()
    }

    # 已覆盖的群体计数（L_g=1，故 0/1 足够；用 counts 统一接口）
    counts = {g: 0 for g in groups}
    chosen: Dict[str, Candidate] = {}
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


def _cover_lp(problem: SelectionProblem, spec: QuotaSpec,
              group_of: Dict[str, object],
              candidates: Optional[Sequence[Candidate]] = None) -> dict:
    """共享的覆盖 LP 构造与连续求解。

    min  sum_u c_u x_u
    s.t. sum_{u in G_g} x_u >= L_g   (每个群体)
         0 <= x_u <= 1
    返回 dict：groups / items / wids / x / lp_cost / A / message。
    每人只保留最便宜合法路线（路线身份不影响配额效用）。
    """
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    spec.validate()
    if spec.mbudget is not None:
        raise ValueError("cover LP supports a single nonnegative route cost only")
    groups = list(spec.groups)
    pool = [c for c in (candidates if candidates is not None else problem.candidates)
            if problem.is_eligible(c)]
    by_worker: Dict[str, List[Candidate]] = {}
    for c in pool:
        by_worker.setdefault(c.wid, []).append(c)
    items = {wid: min(options, key=lambda c: (_unit(problem, c), c.steps, c.tag))
             for wid, options in by_worker.items()}
    wids = sorted(items)
    n = len(wids)
    if n == 0:
        return {"groups": groups, "items": items, "wids": [], "x": [],
                "lp_cost": None, "A": None}

    c_obj = np.array([_unit(problem, items[w]) for w in wids], dtype=float)
    idx = {w: i for i, w in enumerate(wids)}
    A = np.zeros((len(groups), n))
    lo, hi = [], []
    for gi, g in enumerate(groups):
        for w in wids:
            if g in groups_of(group_of, w):
                A[gi, idx[w]] = 1.0
        lo.append(float(spec.lower_of(g)))
        hi.append(np.inf)

    res = milp(c=c_obj,
               constraints=[LinearConstraint(A, np.array(lo), np.array(hi))],
               integrality=np.zeros(n),
               bounds=Bounds(np.zeros(n), np.ones(n)),
               options={"presolve": True})
    if not res.success:
        return {"groups": groups, "items": items, "wids": wids, "x": None,
                "lp_cost": None, "A": A, "message": res.message}
    return {"groups": groups, "items": items, "wids": wids,
            "x": res.x, "lp_cost": float(res.fun), "A": A}


def _coverage(problem: SelectionProblem, spec: QuotaSpec,
              group_of: Dict[str, object], groups: Sequence[str],
              picked: Sequence[str]) -> Tuple[int, List[str]]:
    chosen = set(picked)
    covered = 0
    uncovered: List[str] = []
    for g in groups:
        cnt = sum(1 for w in chosen if g in groups_of(group_of, w))
        if cnt >= spec.lower_of(g):
            covered += 1
        else:
            uncovered.append(g)
    return covered, uncovered


def lp_threshold_audit(problem: SelectionProblem, spec: QuotaSpec,
                       group_of: Dict[str, object],
                       candidates: Optional[Sequence[Candidate]] = None,
                       tau: Optional[float] = None) -> dict:
    """审计标准 LP 放松 + 阈值舍入是否覆盖全部群体（仅作审计，不承担近似保证）。

    若 tau 为空，取 tau = 1 / max_w |groups_of(group_of, w)|。舍入选取
    x_u >= tau 的参与者，并检查各组覆盖数量。

    注意：单独阈值舍入**不保证**覆盖；`uncovered_groups > 0` 时不能把它当作
    可行性恢复方法。带证明的版本见 `lp_rounding_bounded`。
    """
    lp = _cover_lp(problem, spec, group_of, candidates)
    groups = lp["groups"]
    items, wids, x, lp_cost = lp["items"], lp["wids"], lp["x"], lp["lp_cost"]
    if not wids:
        return {"lp_cost": 0.0, "rounded_cost": 0.0, "tau": None,
                "covered_groups": 0, "total_groups": len(groups),
                "uncovered_groups": len(groups), "ratio_to_lp": None,
                "uncovered": list(groups)}
    if x is None:
        return {"lp_cost": None, "rounded_cost": None, "tau": None,
                "covered_groups": None, "total_groups": len(groups),
                "uncovered_groups": None, "ratio_to_lp": None,
                "uncovered": list(groups), "lp_message": lp.get("message")}

    set_sizes = [len(groups_of(group_of, w)) for w in wids]
    max_overlap = max(set_sizes) if set_sizes else 1
    if tau is None:
        tau = 1.0 / max_overlap
    picked = [w for i, w in enumerate(wids) if x[i] >= tau - 1e-12]

    covered, uncovered = _coverage(problem, spec, group_of, groups, picked)
    rounded_cost = sum(_unit(problem, items[w]) for w in picked)
    ratio = rounded_cost / lp_cost if lp_cost not in (None, 0.0) else None

    return {"lp_cost": round(lp_cost, 6), "rounded_cost": round(rounded_cost, 6),
            "tau": round(tau, 6), "max_overlap": max_overlap,
            "covered_groups": covered, "total_groups": len(groups),
            "uncovered_groups": len(uncovered), "ratio_to_lp": round(ratio, 6)
            if ratio is not None else None,
            "uncovered": uncovered,
            "picked": picked}


def lp_rounding_bounded(problem: SelectionProblem, spec: QuotaSpec,
                        group_of: Dict[str, object],
                        candidates: Optional[Sequence[Candidate]] = None,
                        repair: bool = True) -> dict:
    """带证明的条件性 LP 舍入常数近似（集合大小 ≤ Δ）。

    记 Δ = max_w |groups_of(group_of, w)|（每位参与者最多属于的群体数），
    Γ = max_g |{w : g ∈ groups_of(w)}|（每个群体最多被多少参与者覆盖）。

    定理 A（双向有界 Γ ≤ Δ）：令 τ=1/Δ，取 x_u ≥ τ 的参与者即覆盖全部群体。
        证明：若群体 g 未被覆盖，则所有覆盖它的 u 都满足 x_u < 1/Δ，故
        sum_{u∋g} x_u < Γ/Δ ≤ 1，与 LP 约束 sum_{u∋g} x_u ≥ L_g（此处 L_g=1）
        矛盾。成本：对每个被选中的 u 有 c_u ≤ Δ·c_u·x_u，故总成本 ≤ Δ·LP*。

    定理 B（仅有集合大小界，允许 Γ > Δ）：阈值舍入后对每个未覆盖群体补其
        最便宜的覆盖者 u*。因为 c_{u*} ≤ sum_{u∋g} c_u·x_u（c_{u*} 是组内最小
        成本，且 sum_{u∋g} x_u ≥ 1），而每个 u 至多被 |S_u| ≤ Δ 个未覆盖群体
        选中，故修补成本 ≤ Δ·LP*；总成本 ≤ 2Δ·LP*。

    返回 dict：lp_cost、delta、max_degree、bidirectional、tau、
    threshold_cost、threshold_uncovered、repaired_added、total_cost、
    covered、guarantee_factor、guarantee_value、within_guarantee。
    """
    if any(spec.lower_of(g) != 1 for g in spec.groups):
        raise ValueError("lp rounding bound assumes unit lower bound L_g=1")
    lp = _cover_lp(problem, spec, group_of, candidates)
    groups = lp["groups"]
    items, wids, x, lp_cost = lp["items"], lp["wids"], lp["x"], lp["lp_cost"]
    if not wids or x is None:
        return {"lp_cost": lp_cost, "delta": 0, "max_degree": 0,
                "bidirectional": False, "tau": None, "threshold_cost": None,
                "threshold_uncovered": list(groups), "repaired_added": [],
                "total_cost": None, "covered": False,
                "guarantee_factor": None, "guarantee_value": None,
                "within_guarantee": None}

    set_sizes = [len(groups_of(group_of, w)) for w in wids]
    delta = max(1, max(set_sizes))
    group_degree = {g: sum(1 for w in wids if g in groups_of(group_of, w))
                    for g in groups}
    max_degree = max(group_degree.values()) if group_degree else 0
    bidirectional = max_degree <= delta

    tau = 1.0 / delta
    picked = [w for i, w in enumerate(wids) if x[i] >= tau - 1e-12]
    threshold_cost = sum(_unit(problem, items[w]) for w in picked)
    _, uncovered = _coverage(problem, spec, group_of, groups, picked)

    repaired: List[str] = []
    if uncovered and repair:
        chosen = set(picked)
        # 每个未覆盖群体补一个最便宜的覆盖者；补完后重算覆盖，直到收敛。
        for g in list(uncovered):
            options = [w for w in wids if g in groups_of(group_of, w)]
            if not options:
                continue
            best = min(options, key=lambda w: (_unit(problem, items[w]), w))
            if best not in chosen:
                chosen.add(best)
                repaired.append(best)
        picked = sorted(chosen)
        _, uncovered = _coverage(problem, spec, group_of, groups, picked)

    total_cost = sum(_unit(problem, items[w]) for w in picked)
    factor = delta if bidirectional else 2 * delta
    guarantee_value = factor * lp_cost if lp_cost is not None else None
    return {
        "lp_cost": round(lp_cost, 6) if lp_cost is not None else None,
        "delta": delta, "max_degree": max_degree,
        "bidirectional": bidirectional, "tau": round(tau, 6),
        "threshold_cost": round(threshold_cost, 6),
        "threshold_uncovered": uncovered,
        "repaired_added": repaired,
        "total_cost": round(total_cost, 6),
        "covered": not uncovered,
        "picked": picked,
        "guarantee_factor": factor,
        "guarantee_value": round(guarantee_value, 6)
        if guarantee_value is not None else None,
        "within_guarantee": (total_cost <= guarantee_value + 1e-9)
        if guarantee_value is not None else None,
    }


def lp_rounding_frequency(problem: SelectionProblem, spec: QuotaSpec,
                          group_of: Dict[str, object],
                          candidates: Optional[Sequence[Candidate]] = None) -> dict:
    """基于群体度的 LP 阈值舍入（经典 f-近似，无需集合大小与群体度耦合）。

    记 ``Γ = max_g |{u: g ∈ G_u}|``（群体度上界），``L_g = 1``。取阈值
    ``τ = 1/Γ``，选出 ``x_u ≥ τ`` 的参与者。

    保证（无耦合条件）：**全覆盖**，且总成本 ``≤ Γ·LP* ≤ Γ·OPT``。

    证明：若群体 ``g`` 未被覆盖，则覆盖它的所有 ``u`` 均满足 ``x_u < 1/Γ``，
    故 ``Σ_{u∋g} x_u < deg(g)/Γ ≤ 1``，与 LP 约束 ``Σ_{u∋g} x_u ≥ 1`` 矛盾。
    成本方面，对每个被选中的 ``u`` 有 ``c_u ≤ Γ·c_u·x_u``，求和即得。

    此结论不要求 ``Γ ≤ Δ``（集合大小上界），因此对那些元素度远小于集合
    大小的实例，其界远好于基于 ``Δ`` 的方法。不支持上界、多资源预算，
    且要求全部下界为 1。
    """
    if any(spec.lower_of(g) != 1 for g in spec.groups):
        raise ValueError("lp frequency rounding assumes unit lower bound L_g=1")
    lp = _cover_lp(problem, spec, group_of, candidates)
    groups = lp["groups"]
    items, wids, x, lp_cost = lp["items"], lp["wids"], lp["x"], lp["lp_cost"]
    if not wids or x is None:
        return {"lp_cost": lp_cost, "gamma": 0, "tau": None,
                "covered": False, "total_cost": None,
                "uncovered": list(groups),
                "guarantee_factor": None,
                "guarantee_value": None,
                "within_guarantee": None,
                "lp_message": lp.get("message") if lp_cost is None else None}

    group_degree = {g: sum(1 for w in wids if g in groups_of(group_of, w))
                    for g in groups}
    gamma = max(1, max(group_degree.values()) if group_degree else 0)
    tau = 1.0 / gamma

    picked = [w for i, w in enumerate(wids) if x[i] >= tau - 1e-12]
    total_cost = sum(_unit(problem, items[w]) for w in picked)
    covered_count, uncovered = _coverage(problem, spec, group_of, groups, picked)

    guarantee_value = gamma * lp_cost if lp_cost is not None else None
    return {
        "lp_cost": round(lp_cost, 6) if lp_cost is not None else None,
        "gamma": gamma, "tau": round(tau, 6),
        "threshold_cost": round(total_cost, 6),
        "total_cost": round(total_cost, 6),
        "covered": not uncovered,
        "covered_groups": covered_count,
        "uncovered": uncovered,
        "picked": picked,
        "guarantee_factor": gamma,
        "guarantee_value": round(guarantee_value, 6)
        if guarantee_value is not None else None,
        "within_guarantee": (total_cost <= guarantee_value + 1e-9)
        if guarantee_value is not None else None,
    }


def lp_rounding_best(problem: SelectionProblem, spec: QuotaSpec,
                     group_of: Dict[str, object],
                     candidates: Optional[Sequence[Candidate]] = None) -> dict:
    """在频率舍入（Δ 界）与阈值舍入+修补（2Δ 界）之间取较低成本可行解。

    返回 ``min(Γ, 2Δ)·LP*`` 界的可验证上界实现，并附带两路结果。
    """
    if any(spec.lower_of(g) != 1 for g in spec.groups):
        raise ValueError("LP rounding bound assumes unit lower bound L_g=1")
    freq = lp_rounding_frequency(problem, spec, group_of, candidates)
    rep = lp_rounding_bounded(problem, spec, group_of, candidates,
                              repair=True)
    lp_cost = freq["lp_cost"]
    candidates_ = []
    if freq["covered"]:
        candidates_.append((freq["total_cost"], freq["guarantee_factor"],
                            "frequency", freq))
    if rep["covered"]:
        candidates_.append((rep["total_cost"], rep["guarantee_factor"],
                            "repair", rep))
    if lp_cost is None:
        return {"lp_cost": None, "covered": False, "chosen": None,
                "total_cost": None, "guarantee_factor": None,
                "guarantee_value": None, "within_guarantee": None,
                "frequency": freq, "repair": rep}
    bound_factor = min(
        (freq["gamma"] if freq["covered"] else float("inf")),
        (rep["guarantee_factor"] if rep["covered"] else float("inf")))
    if not candidates_:
        return {"lp_cost": round(lp_cost, 6), "covered": False,
                "chosen": None, "total_cost": None,
                "guarantee_factor": None,
                "guarantee_value": None, "within_guarantee": None,
                "bound_factor": bound_factor,
                "frequency": freq, "repair": rep}
    best_cost, best_factor, method, best_detail = min(
        candidates_, key=lambda t: (t[0], t[1]))
    guarantee_value = bound_factor * lp_cost
    return {
        "lp_cost": round(lp_cost, 6),
        "covered": True, "chosen": method,
        "total_cost": round(best_cost, 6),
        "guarantee_factor": best_factor,
        "guarantee_value": round(guarantee_value, 6),
        "within_guarantee": best_cost <= guarantee_value + 1e-9,
        "bound_factor": bound_factor,
        "frequency": freq, "repair": rep,
    }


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
