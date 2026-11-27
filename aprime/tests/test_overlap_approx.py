# -*- coding: utf-8 -*-
"""Tests for the overlap-cover approximation and its lower bound."""

from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from aprime.solvers.overlap_approx import greedy_overlap_cover  # noqa: E402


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
