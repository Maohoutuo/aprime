# -*- coding: utf-8 -*-
"""多资源预算的可行性判定、筛查与最小松弛。"""

from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aprime.analysis import diagnostics as D
from aprime.analysis import feasibility_ilp as F
from aprime.config import APrimeConfig
from aprime.model import Candidate, SelectionProblem
from aprime.quota import MultiResourceBudget, QuotaSpec, screen


def _cand(wid: str, cells, steps: int, sat: float = 0.9) -> Candidate:
    seq = [int(c) for c in cells]
    seq = seq + [seq[-1]] * max(0, steps - len(seq))
    return Candidate(wid=wid, path=tuple((c, 0, i) for i, c in enumerate(seq)),
                     cells=frozenset((int(c), 0) for c in cells), sat=float(sat))


def _problem(cands, budget: float, theta: float = 0.0) -> SelectionProblem:
    cfg = APrimeConfig(theta=theta, budget_kind="steps", budget=float(budget))
    return SelectionProblem(instance=types.SimpleNamespace(budget=float(budget)),
                            candidates=list(cands), cfg=cfg)


def _two_region() -> MultiResourceBudget:
    return MultiResourceBudget(caps={"0": 2.0, "1": 2.0}, n_resources=2)


def test_single_budget_feasible_but_regions_infeasible():
    # 两个参与者各需 3 步：总预算 6 够，但 x 坐标都落在区域 0 ⇒ 区域 0 需要 6 > 2
    cands = [_cand("a", {0, 2, 4}, 3), _cand("b", {0, 2, 4}, 3)]
    prob = _problem(cands, budget=6)
    spec = QuotaSpec(lower={"g": 2}, mbudget=_two_region())
    group_of = {"a": "g", "b": "g"}

    assert screen(prob, spec, group_of).clearly_infeasible
    assert D.diagnose(prob, spec, group_of).feasible is False
    assert F.feasible(prob, spec, group_of).feasible is False


def test_regions_feasible_when_caps_allow():
    cands = [_cand("a", {0, 1, 1}, 3), _cand("b", {0, 1, 1}, 3)]
    prob = _problem(cands, budget=6)
    spec = QuotaSpec(lower={"g": 2}, mbudget=_two_region())
    group_of = {"a": "g", "b": "g"}

    res = D.diagnose(prob, spec, group_of)
    assert res.feasible is True
    assert res.counts == {"g": 2}


def test_route_choice_matters_under_multi_resource():
    # 每人都有两条路线：一条只走区域 0，一条只走区域 1（成本相同）。
    # 若每人事先只保留一条代表路线，两人会挤在同一区域而超支；
    # 路线级 MILP 应让一人走区域 0、另一人走区域 1。
    def worker_routes(wid: str) -> list:
        return [Candidate(wid=wid, path=((0, 0, 0), (2, 0, 1), (4, 0, 2)),
                          cells=frozenset({(0, 0), (2, 0), (4, 0)}), sat=0.9),
                Candidate(wid=wid, path=((1, 0, 0), (3, 0, 1), (5, 0, 2)),
                          cells=frozenset({(1, 0), (3, 0), (5, 0)}), sat=0.9)]

    cands = worker_routes("a") + worker_routes("b")
    prob = _problem(cands, budget=100)
    spec = QuotaSpec(lower={"g": 2}, mbudget=MultiResourceBudget(
        caps={"0": 3.0, "1": 3.0}, n_resources=2))
    group_of = {"a": "g", "b": "g"}

    res = F.feasible(prob, spec, group_of)
    assert res.feasible is True
    regions = sorted(round(spec.mbudget.cost(c).get("0", 0.0), 3) for c in res.selected)
    assert regions == [0.0, 3.0]  # 一人走区域 0、一人走区域 1


def test_single_region_cost_over_capacity_is_infeasible():
    # 所有人只能走区域 0：两条路线共 6 > 容量 2 ⇒ 多资源判定必须拒绝（折成总量会漏判）
    cands = [_cand("a", {0, 2, 4}, 3), _cand("b", {0, 2, 4}, 3)]
    prob = _problem(cands, budget=6)
    spec = QuotaSpec(lower={"g": 2}, mbudget=_two_region())
    group_of = {"a": "g", "b": "g"}
    assert F.feasible(prob, spec, group_of).feasible is False


def test_min_capacity_increase_reports_shortfall_by_resource():
    cands = [_cand("a", {0, 2, 4}, 3)]
    prob = _problem(cands, budget=6)
    spec = QuotaSpec(lower={"g": 1}, mbudget=_two_region())
    group_of = {"a": "g"}

    rel = F.min_budget_increase(prob, spec, group_of)
    assert rel["status"] == "ok"
    assert rel["increase_by_resource"]["0"] == 1.0
    assert rel["increase_by_resource"]["1"] == 0.0
    relaxed = QuotaSpec(lower={"g": 1}, mbudget=MultiResourceBudget(
        caps={"0": 3.0, "1": 2.0}, n_resources=2))
    assert F.feasible(prob, relaxed, group_of).feasible is True


def test_screen_is_necessary_only_for_overlapping_groups():
    # 重叠分组 + 区域容量：逐资源必要条件全过，但名额组合起来需要 3 条路线，
    # 而区域 0 只能容纳 2 条 —— 只有逐点搜索能发现这种耦合。
    cands = [_cand("w1", {0, 2, 4}, 3), _cand("w2", {0, 2, 4}, 3),
             _cand("w3", {0, 2, 4}, 3)]
    prob = _problem(cands, budget=100)
    spec = QuotaSpec(lower={"A": 2, "B": 2}, mbudget=MultiResourceBudget(
        caps={"0": 6.0, "1": 6.0}, n_resources=2))
    group_of = {"w1": ["A", "B"], "w2": ["A"], "w3": ["B"]}

    assert screen(prob, spec, group_of).clearly_infeasible is False
    assert D.diagnose(prob, spec, group_of).feasible is False
    assert F.feasible(prob, spec, group_of).feasible is False
