# -*- coding: utf-8 -*-
"""Tests for the overlap-cover approximation and its lower bound."""

from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from aprime.solvers.overlap_approx import (  # noqa: E402
    exact_min_cost,
    greedy_bounded_overlap_cover,
    greedy_overlap_cover,
    lp_rounding_best,
    lp_rounding_bounded,
    lp_rounding_frequency,
    lp_threshold_audit,
)


def _candidate(wid, cost):
    return Candidate(wid=wid,
                     path=tuple((i, 0, i) for i in range(cost)),
                     cells=frozenset((i, 0) for i in range(cost)), sat=1.0)


def _problem():
    cands = [_candidate("w0", 1), _candidate("w1", 2), _candidate("w2", 3)]
    return SelectionProblem(types.SimpleNamespace(budget=20.0), cands,
                            APrimeConfig(theta=0.0, budget=20.0,
                                         budget_kind="steps"))


def test_overlap_greedy_covers_shared_groups():
    problem = _problem()
    groups = {"w0": ("a", "b"), "w1": ("a",), "w2": ("b",)}
    result = greedy_overlap_cover(problem, QuotaSpec(lower={"a": 1, "b": 1}), groups)
    assert result.feasible
    assert [c.wid for c in result.selected] == ["w0"]
    assert result.lower_bound == 1.0


def test_overlap_greedy_handles_double_overlap():
    """三个成员关系完全重叠的人可以一次同时填满两组，`feasible` 应为真。"""
    problem = _problem()
    groups = {"w0": ("a", "b"), "w1": ("a", "b"), "w2": ("a", "b")}
    result = greedy_overlap_cover(problem, QuotaSpec(lower={"a": 2, "b": 2}), groups)
    assert result.feasible
    assert result.counts == {"a": 2, "b": 2}
    assert len({c.wid for c in result.selected}) == len(result.selected) == 2


def test_overlap_greedy_reports_deficit_when_short():
    """卷够的人不足时返回缺口，而不是悄悄判可行。"""
    problem = _problem()
    groups = {"w0": ("a",), "w1": ("a",), "w2": ("b",)}
    result = greedy_overlap_cover(problem, QuotaSpec(lower={"a": 2, "b": 2}), groups)
    assert not result.feasible
    assert result.deficits == {"b": 1}


def test_overlap_greedy_marks_budget_overrun_infeasible():
    problem = _problem()
    problem.cfg.budget = 2.0
    groups = {"w0": ("a",), "w1": ("a",), "w2": ("b",)}
    result = greedy_overlap_cover(problem, QuotaSpec(lower={"a": 1, "b": 1}), groups)
    assert result.cost > problem.cfg.budget
    assert not result.feasible


def test_capped_group_coverage_is_submodular():
    groups = {"w0": ("a", "b"), "w1": ("a",), "w2": ("b",)}
    lower = {"a": 1, "b": 2}

    def utility(wids):
        return sum(min(lower[g], sum(g in groups[w] for w in wids))
                   for g in lower)

    # Exhaustively verify diminishing returns for all A subseteq B and x outside B.
    universe = set(groups)
    for a_mask in range(1 << len(universe)):
        A = {w for i, w in enumerate(sorted(universe)) if a_mask & (1 << i)}
        for b_mask in range(1 << len(universe)):
            B = {w for i, w in enumerate(sorted(universe)) if b_mask & (1 << i)}
            if not A.issubset(B):
                continue
            for x in universe - B:
                assert utility(A | {x}) - utility(A) >= utility(B | {x}) - utility(B)


def test_exact_min_cost_matches_greedy_on_shared_cover():
    from aprime.solvers.overlap_approx import exact_min_cost

    problem = _problem()
    groups = {"w0": ("a", "b"), "w1": ("a",), "w2": ("b",)}
    spec = QuotaSpec(lower={"a": 1, "b": 1})
    exact_ok, exact_cost, _ = exact_min_cost(problem, spec, groups)
    approx = greedy_overlap_cover(problem, spec, groups)
    assert exact_ok and approx.feasible
    assert approx.cost == exact_cost == 1.0


def test_upper_quota_is_explicitly_unsupported():
    import pytest

    problem = _problem()
    groups = {"w0": ("a", "b"), "w1": ("a",), "w2": ("b",)}
    with pytest.raises(ValueError, match="lower quotas only"):
        greedy_overlap_cover(problem, QuotaSpec(lower={"a": 1}, upper={"a": 1}), groups)


def test_overlap_result_is_deterministic():
    problem = _problem()
    groups = {"w0": ("a", "b"), "w1": ("a",), "w2": ("b",)}
    spec = QuotaSpec(lower={"a": 1, "b": 1})
    a = greedy_overlap_cover(problem, spec, groups)
    b = greedy_overlap_cover(problem, spec, groups)
    assert [c.wid for c in a.selected] == [c.wid for c in b.selected]
    assert a.counts == b.counts


def test_bounded_greedy_rejects_non_unit_lower_bound():
    import pytest

    problem = _problem()
    groups = {"w0": ("a", "b"), "w1": ("a",), "w2": ("b",)}
    with pytest.raises(ValueError, match="unit lower bound"):
        greedy_bounded_overlap_cover(problem, QuotaSpec(lower={"a": 2}), groups)


def test_bounded_greedy_respects_h_delta_against_opt():
    """Δ=2 循环覆盖：贪心成本不超过 H_2 * OPT（OPT=2，H_2=1.5）。"""
    cands = [_candidate("w0", 1), _candidate("w1", 1), _candidate("w2", 1),
             _candidate("w3", 1)]
    problem = SelectionProblem(types.SimpleNamespace(budget=20.0), cands,
                               APrimeConfig(theta=0.0, budget=20.0,
                                            budget_kind="steps"))
    groups = {"w0": ("g0", "g1"), "w1": ("g1", "g2"),
              "w2": ("g2", "g3"), "w3": ("g3", "g0")}
    spec = QuotaSpec(lower={"g0": 1, "g1": 1, "g2": 1, "g3": 1})
    exact_ok, opt_cost, _ = exact_min_cost(problem, spec, groups)
    result = greedy_bounded_overlap_cover(problem, spec, groups)
    assert exact_ok
    assert result.feasible
    h2 = 1.0 + 1.0 / 2.0
    assert result.cost <= h2 * opt_cost + 1e-9
    assert opt_cost == 2.0


def test_lp_audit_is_relaxation_lower_bound():
    """LP 放松最优值不应超过整数 OPT。"""
    problem = _problem()
    groups = {"w0": ("a", "b"), "w1": ("b",), "w2": ("c",)}
    spec = QuotaSpec(lower={"a": 1, "b": 1, "c": 1})
    exact_ok, opt_cost, _ = exact_min_cost(problem, spec, groups)
    audit = lp_threshold_audit(problem, spec, groups)
    assert exact_ok and opt_cost is not None
    assert audit["lp_cost"] is not None
    assert audit["lp_cost"] <= opt_cost + 1e-9
    assert audit["max_overlap"] == 2
    assert 0.0 < audit["tau"] <= 1.0


def test_lp_threshold_report_is_deterministic():
    problem = _problem()
    groups = {"w0": ("a", "b"), "w1": ("b",)}
    spec = QuotaSpec(lower={"a": 1, "b": 1})
    a = lp_threshold_audit(problem, spec, groups)
    b = lp_threshold_audit(problem, spec, groups)
    assert a == b


def test_lp_rounding_theorem_a_bidirectional_covers_all():
    """定理 A：Δ=2、群体度也为 2 的 4 环，阈值舍入必然全覆盖，成本 ≤ Δ·LP*。"""
    cands = [_candidate(f"w{i}", 1) for i in range(4)]
    problem = SelectionProblem(types.SimpleNamespace(budget=20.0), cands,
                               APrimeConfig(theta=0.0, budget=20.0,
                                            budget_kind="steps"))
    groups = {"w0": ("g0", "g1"), "w1": ("g1", "g2"),
              "w2": ("g2", "g3"), "w3": ("g3", "g0")}
    spec = QuotaSpec(lower={f"g{i}": 1 for i in range(4)})
    out = lp_rounding_bounded(problem, spec, groups)
    assert out["bidirectional"] is True
    assert out["delta"] == 2 and out["max_degree"] == 2
    assert out["covered"] is True
    assert out["repaired_added"] == []
    assert out["guarantee_factor"] == 2
    assert out["total_cost"] <= out["guarantee_value"] + 1e-9


def test_lp_rounding_theorem_b_repair_covers_and_stays_in_bound():
    """定理 B：集合大小 ≤ Δ 时，阈值舍入 + 修补必然全覆盖且成本 ≤ 2Δ·LP*。"""
    cands = [_candidate("w0", 1), _candidate("w1", 2), _candidate("w2", 3)]
    problem = SelectionProblem(types.SimpleNamespace(budget=20.0), cands,
                               APrimeConfig(theta=0.0, budget=20.0,
                                            budget_kind="steps"))
    groups = {"w0": ("a", "b"), "w1": ("b",), "w2": ("c",)}
    spec = QuotaSpec(lower={"a": 1, "b": 1, "c": 1})
    out = lp_rounding_bounded(problem, spec, groups)
    assert out["delta"] == 2
    assert out["covered"] is True
    assert out["within_guarantee"] is True
    assert out["total_cost"] <= out["guarantee_value"] + 1e-9


def test_lp_rounding_repair_fixes_threshold_failure():
    """固定实例：阈值舍入确实漏覆盖 g1，修补后必须全覆盖且不超 2Δ·LP*。"""
    group_of = {
        "w0000": ("g0", "g4"), "w0001": ("g0", "g2", "g3"),
        "w0002": ("g0", "g5"), "w0003": ("g3", "g4"),
        "w0004": ("g0", "g4"), "w0005": ("g0", "g4"),
        "w0006": ("g0", "g4"), "w0007": ("g1", "g3"),
        "w0008": ("g1",), "w0009": ("g4",),
        "w0010": ("g1", "g4", "g5"), "w0011": ("g0", "g2", "g5"),
        "c0000": ("g0", "g1"), "c0001": ("g1", "g2"),
        "c0002": ("g2", "g3"), "c0003": ("g3", "g4"),
        "c0004": ("g4", "g5"), "c0005": ("g0", "g5"),
    }
    costs = {
        "w0000": 5, "w0001": 9, "w0002": 4, "w0003": 4, "w0004": 5,
        "w0005": 3, "w0006": 6, "w0007": 4, "w0008": 3, "w0009": 8,
        "w0010": 1, "w0011": 1, "c0000": 1, "c0001": 1, "c0002": 7,
        "c0003": 6, "c0004": 8, "c0005": 7,
    }
    cands = [_candidate(w, costs[w]) for w in sorted(group_of)]
    problem = SelectionProblem(types.SimpleNamespace(budget=1e9), cands,
                               APrimeConfig(theta=0.0, budget=1e9,
                                            budget_kind="steps"))
    spec = QuotaSpec(lower={f"g{i}": 1 for i in range(6)})
    raw = lp_rounding_bounded(problem, spec, group_of, repair=False)
    fixed = lp_rounding_bounded(problem, spec, group_of, repair=True)
    assert raw["threshold_uncovered"] == ["g1"]
    assert fixed["covered"] is True
    assert fixed["repaired_added"]
    assert fixed["delta"] == 3
    assert fixed["guarantee_factor"] == 6
    assert fixed["within_guarantee"] is True
    assert fixed["total_cost"] >= raw["threshold_cost"] - 1e-9


def test_lp_rounding_repair_is_monotone_in_coverage():
    """关闭修补时可能留缺口；打开修补后必须覆盖，且不丢已覆盖群体。"""
    import random

    rng = random.Random(7)
    for _ in range(30):
        q, n = 6, 12
        labels = [f"g{i}" for i in range(q)]
        groups = {}
        cands = []
        for i in range(n):
            size = rng.randint(1, 3)
            groups[f"w{i}"] = tuple(sorted(rng.sample(labels, size)))
            cands.append(_candidate(f"w{i}", rng.randint(1, 9)))
        for j, g in enumerate(labels):
            groups[f"c{j}"] = (g,)
            cands.append(_candidate(f"c{j}", rng.randint(1, 9)))
        problem = SelectionProblem(types.SimpleNamespace(budget=1e9), cands,
                                   APrimeConfig(theta=0.0, budget=1e9,
                                                budget_kind="steps"))
        spec = QuotaSpec(lower={g: 1 for g in labels})
        raw = lp_rounding_bounded(problem, spec, groups, repair=False)
        fixed = lp_rounding_bounded(problem, spec, groups, repair=True)
        assert fixed["covered"] is True
        assert fixed["total_cost"] >= raw["total_cost"] - 1e-9
        assert fixed["within_guarantee"] is True


def test_lp_rounding_frequency_covers_without_coupling():
    """Γ=5 > Δ=2 时频率舍入仍全覆盖，且成本 ≤ Γ·LP*（不需要 Γ ≤ Δ）。"""
    cands = [_candidate(f"w{i}", i + 1) for i in range(5)]
    problem = SelectionProblem(types.SimpleNamespace(budget=1e9), cands,
                               APrimeConfig(theta=0.0, budget=1e9,
                                            budget_kind="steps"))
    groups = {f"w{i}": ("g0", "g1") for i in range(5)}
    spec = QuotaSpec(lower={"g0": 1, "g1": 1})
    out = lp_rounding_frequency(problem, spec, groups)
    assert out["gamma"] == 5
    assert out["covered"] is True
    assert out["uncovered"] == []
    assert out["guarantee_factor"] == 5
    assert out["within_guarantee"] is True
    # 旧的双向有界条件不成立，说明频率界确实不依赖该耦合
    rep = lp_rounding_bounded(problem, spec, groups)
    assert rep["bidirectional"] is False
    assert rep["max_degree"] == 5 and rep["delta"] == 2


def test_lp_rounding_frequency_rejects_non_unit_lower():
    import pytest

    problem = _problem()
    groups = {"w0": ("a", "b"), "w1": ("a",), "w2": ("b",)}
    with pytest.raises(ValueError, match="unit lower bound"):
        lp_rounding_frequency(problem, QuotaSpec(lower={"a": 2, "b": 1}), groups)


def test_lp_rounding_best_within_min_bound():
    """min(Γ, 2Δ) 界：最优两路取小后仍满足保证且覆盖。"""
    cands = [_candidate(f"w{i}", i + 2) for i in range(6)]
    problem = SelectionProblem(types.SimpleNamespace(budget=1e9), cands,
                               APrimeConfig(theta=0.0, budget=1e9,
                                            budget_kind="steps"))
    groups = {
        "w0": ("g0", "g1", "g2"), "w1": ("g0", "g1"), "w2": ("g1", "g2"),
        "w3": ("g0",), "w4": ("g2",), "w5": ("g0", "g1", "g2"),
    }
    spec = QuotaSpec(lower={"g0": 1, "g1": 1, "g2": 1})
    out = lp_rounding_best(problem, spec, groups)
    assert out["covered"] is True
    assert out["within_guarantee"] is True
    assert out["chosen"] in ("frequency", "repair")
    assert out["guarantee_factor"] >= 1
    assert out["bound_factor"] == min(
        out["frequency"]["guarantee_factor"] if out["frequency"]["covered"]
        else float("inf"),
        out["repair"]["guarantee_factor"] if out["repair"]["covered"]
        else float("inf"),
    )
    exact_ok, opt_cost, _ = exact_min_cost(problem, spec, groups)
    assert exact_ok
    assert out["total_cost"] <= out["bound_factor"] * out["lp_cost"] + 1e-9
    assert opt_cost is not None and opt_cost > 0


def _all_but_one(k):
    """族 A：k 个集合 × k 个群体，S_j 覆盖除 g_j 外的全部群体。"""
    labels = [f"g{i}" for i in range(k)]
    group_of = {f"S{j:02d}": tuple(g for i, g in enumerate(labels) if i != j)
                for j in range(k)}
    cands = [_candidate(w, 1) for w in sorted(group_of)]
    problem = SelectionProblem(types.SimpleNamespace(budget=1e9), cands,
                               APrimeConfig(theta=0.0, budget=1e9,
                                            budget_kind="steps"))
    return problem, QuotaSpec(lower={g: 1 for g in labels}), group_of


def test_frequency_bound_is_tight_on_all_but_one_family():
    """族 A 的 LP 最优解唯一（对称），故频率舍入必然精确取等 cost == Γ·LP*。

    这是与求解器无关的紧性证据：Γ·LP* 作为 LP* 的函数不可再改进。
    注意返回的 lp_cost 已四舍五入到 6 位小数，故比较用 rel=1e-5。
    """
    for k in (3, 4, 5, 6):
        problem, spec, group_of = _all_but_one(k)
        out = lp_rounding_frequency(problem, spec, group_of)
        assert out["gamma"] == k - 1
        assert out["covered"] is True
        assert out["lp_cost"] == pytest.approx(k / (k - 1), rel=1e-5)
        assert out["total_cost"] == pytest.approx(k, rel=1e-9)
        # 精确取等：cost == Γ · LP*
        assert out["total_cost"] == pytest.approx(
            out["gamma"] * out["lp_cost"], rel=1e-5)
        so_ok, opt_cost, _ = exact_min_cost(problem, spec, group_of)
        assert so_ok
        assert opt_cost == pytest.approx(2.0, rel=1e-9)


def test_frequency_bound_never_exceeded_across_families():
    """界成立性检查：任何族上都不能出现 cost > Γ·LP*（否则是实现 bug）。"""
    cases = []
    for k in (3, 4, 6):
        problem, spec, group_of = _all_but_one(k)
        cases.append((problem, spec, group_of))
    # 完全图三角形族：Δ=3，Γ 大，LP 有多个最优解
    import itertools

    for m in (4, 5, 6):
        verts = [f"v{i}" for i in range(m)]
        group_of = {f"T{idx:03d}": tuple(tri)
                    for idx, tri in enumerate(itertools.combinations(verts, 3))}
        cands = [_candidate(w, 1) for w in sorted(group_of)]
        problem = SelectionProblem(types.SimpleNamespace(budget=1e9), cands,
                                   APrimeConfig(theta=0.0, budget=1e9,
                                                budget_kind="steps"))
        spec = QuotaSpec(lower={v: 1 for v in verts})
        cases.append((problem, spec, group_of))

    for problem, spec, group_of in cases:
        out = lp_rounding_frequency(problem, spec, group_of)
        assert out["covered"] is True
        assert out["total_cost"] <= out["gamma"] * out["lp_cost"] * (1 + 1e-5)
        assert out["within_guarantee"] is True
        rep = lp_rounding_bounded(problem, spec, group_of, repair=True)
        assert rep["covered"] is True
        assert rep["total_cost"] <= (
            2 * rep["delta"] * rep["lp_cost"] * (1 + 1e-5))
