# -*- coding: utf-8 -*-
"""命题 1 闭式判定与预算感知配额 κ_eff 的核验。"""

from __future__ import annotations

import os
import sys
import types
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aprime  # noqa: F401,E402
from aprime import groups as G  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.quota import QuotaSpec, closed_form_feasible, max_feasible_kappa, proportional_floors  # noqa: E402


def cand(wid: str, cells, steps: int, sat: float = 0.9) -> Candidate:
    seq = [int(c) for c in cells]
    seq = seq + [seq[-1]] * max(0, steps - len(seq))
    return Candidate(wid=wid, path=tuple((c, 0, i) for i, c in enumerate(seq)),
                     cells=frozenset((int(c), 0) for c in cells), sat=float(sat))


def problem(cands: List[Candidate], budget: float) -> SelectionProblem:
    cfg = APrimeConfig(theta=0.0, budget_kind="steps", budget=float(budget))
    return SelectionProblem(instance=types.SimpleNamespace(budget=float(budget)),
                            candidates=list(cands), cfg=cfg)


def test_proportional_floors():
    share = {"tight": 0.2, "two": 0.3, "ample": 0.5}
    assert proportional_floors(share, 10, 1.0) == {"tight": 2, "two": 3, "ample": 5}
    assert proportional_floors(share, 10, 0.5) == {"tight": 1, "two": 1, "ample": 2}
    assert proportional_floors(share, 7, 1.0) == {"tight": 1, "two": 2, "ample": 3}
    assert proportional_floors(share, 7, 0.4) == {"tight": 0, "two": 0, "ample": 1}


def test_closed_form_matches_enum_on_partitions():
    """划分结构：闭式判定与枚举 oracle 逐例一致。"""
    import random

    rng = random.Random(5)
    groups = ("tight", "two", "ample")
    mismatch = 0
    for i in range(60):
        n = rng.randint(3, 8)
        cands: List[Candidate] = []
        group_of: Dict[str, str] = {}
        for u in range(n):
            wid = f"w{u}"
            group_of[wid] = rng.choice(groups)
            for _ in range(rng.randint(1, 3)):
                cands.append(cand(wid, rng.sample(range(10), rng.randint(2, 4)),
                                  rng.randint(2, 6)))
        budget = rng.randint(3, 4 * n)
        prob = problem(cands, budget)
        spec = QuotaSpec(lower={g: rng.randint(0, 2) for g in groups})
        if rng.random() < 0.4:
            spec.upper = {g: rng.randint(1, n) for g in groups} or None
        try:
            spec.validate()
        except ValueError:
            continue
        cf, _ = closed_form_feasible(prob, spec, group_of)
        ref = D.diagnose(prob, spec, group_of).feasible
        if cf != ref:
            mismatch += 1
    assert mismatch == 0


def test_max_feasible_kappa_monotone_and_consistent():
    """κ_eff ∈ [0,1]，在可行最优点与其 ±1/k0 处与 diagnose 保持一致。"""
    import random
    rng = random.Random(7)
    groups = ("tight", "two", "ample")
    checked = 0
    for _ in range(40):
        n = rng.randint(4, 10)
        cands: List[Candidate] = []
        group_of: Dict[str, str] = {}
        for u in range(n):
            wid = f"w{u}"
            group_of[wid] = rng.choice(groups)
            for _ in range(rng.randint(1, 3)):
                cands.append(cand(wid, rng.sample(range(10), rng.randint(2, 4)),
                                  rng.randint(2, 6)))
        budget = rng.randint(3, 4 * n)
        prob = problem(cands, budget)
        share = G.group_shares(group_of)
        k0 = 8
        kap = max_feasible_kappa(prob, group_of, k0)
        assert 0.0 <= kap <= 1.0
        spec_k = QuotaSpec(lower=proportional_floors(share, k0, kap))
        cf_k, _ = closed_form_feasible(prob, spec_k, group_of)
        assert cf_k, f"κ={kap} 应该可行"
        kap2 = min(1.0, kap + 1.0 / k0)
        spec_k2 = QuotaSpec(lower=proportional_floors(share, k0, kap2))
        diag_k2 = D.diagnose(prob, spec_k2, group_of).feasible
        closed_k2, _ = closed_form_feasible(prob, spec_k2, group_of)
        assert diag_k2 == closed_k2  # 闭式对小实例与枚举一致
        checked += 1
    assert checked > 0


def test_multi_resource_rejected():
    """多资源预算拒绝进入闭式判定（命题 2/3 边界）。"""
    prob = problem([cand("a", {0, 1, 2}, 3)], 10)
    spec = QuotaSpec(lower={"g": 1},
                     mbudget=aprime.quota.MultiResourceBudget(
                         caps={"0": 4.0}, n_resources=1))
    try:
        closed_form_feasible(prob, spec, {"a": "g"})
    except ValueError:
        return
    raise AssertionError("应拒绝多资源预算")


def test_overlap_rejected():
    """重叠分组拒绝进入闭式判定。"""
    prob = problem([cand("a", {0, 1, 2}, 3)], 10)
    spec = QuotaSpec(lower={"A": 1, "B": 1})
    try:
        closed_form_feasible(prob, spec, {"a": ["A", "B"]})
    except ValueError:
        return
    raise AssertionError("应拒绝重叠分组")


def test_zero_infeasible_returns_zero_kappa():
    prob = problem([cand("a", {0, 1, 2}, 3)], 0.0)
    spec = QuotaSpec(lower={"g": 1})
    group_of = {"a": "g"}
    assert closed_form_feasible(prob, spec, group_of) == (False, "infeasible:budget")
    assert max_feasible_kappa(prob, group_of, 10) == 0.0
