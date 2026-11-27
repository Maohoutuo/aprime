# -*- coding: utf-8 -*-
"""公平排序/配额类文献基线的离线测试。

守住四条容易被悄悄破坏的性质：

1. 返回的解必须**真的可行**（``problem.feasible``），否则基线会被误判成"更强"；
2. 每人至多一条路线（文献基线最容易漏的约束）；
3. 重叠分组必须**显式报错**，不能静默取一个标签把基线做好看；
4. 同输入必须同输出（确定性），否则对照实验无法复现。
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.dense import make_dense_instance  # noqa: E402
from aprime.groups import capability_groups  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.solvers.lit_baselines import (  # noqa: E402
    fair_greedy_quota,
    proportional_round_robin,
)


@pytest.fixture(scope="module")
def prob_and_groups():
    inst = make_dense_instance("tdrive", "small", n_workers=8, seed=0, index=0)
    cands = build_candidates(inst, k=8, seed=0, lams=(1.0, 0.5, 0.0), n_random=2)
    prob = make_problem(inst, cands, APrimeConfig(theta=0.0, k_cand=8, budget=80.0))
    return prob, capability_groups(prob, scheme="value")


def test_round_robin_returns_feasible_solution(prob_and_groups):
    prob, groups = prob_and_groups
    sel, info = proportional_round_robin(prob, groups, kappa=0.8, k_target=6)
    assert sel, "应当选出非空解"
    assert prob.feasible(sel)
    assert info["selected"] == len(sel)


def test_fair_greedy_quota_returns_feasible_solution(prob_and_groups):
    prob, groups = prob_and_groups
    sel, info = fair_greedy_quota(prob, groups, kappa=0.8, k_target=6)
    assert sel
    assert prob.feasible(sel)
    assert "floors_met" in info


def test_at_most_one_route_per_worker(prob_and_groups):
    prob, groups = prob_and_groups
    for fn in (proportional_round_robin, fair_greedy_quota):
        sel, _ = fn(prob, groups, kappa=0.8, k_target=6)
        wids = [c.wid for c in sel]
        assert len(wids) == len(set(wids)), "%s 给同一人分了多条路线" % fn.__name__


def test_overlapping_groups_are_rejected(prob_and_groups):
    prob, _ = prob_and_groups
    wid = prob.eligible_workers()[0]
    overlapping = {w: "g0" for w in prob.eligible_workers()}
    overlapping[wid] = ["g0", "g1"]
    with pytest.raises(ValueError, match="划分分组"):
        proportional_round_robin(prob, overlapping, kappa=0.8, k_target=6)


def test_deterministic(prob_and_groups):
    prob, groups = prob_and_groups
    a, _ = proportional_round_robin(prob, groups, kappa=0.8, k_target=6)
    b, _ = proportional_round_robin(prob, groups, kappa=0.8, k_target=6)
    assert [c.wid for c in a] == [c.wid for c in b]


def test_respects_k_target(prob_and_groups):
    prob, groups = prob_and_groups
    sel, _ = proportional_round_robin(prob, groups, kappa=1.0, k_target=3)
    assert len(sel) <= 3


def test_single_label_input_accepted(prob_and_groups):
    """单标签（含单元素容器）应被接受并规范化。"""
    prob, _ = prob_and_groups
    wrapped = {w: ["g0"] for w in prob.eligible_workers()}
    sel, _ = proportional_round_robin(prob, wrapped, kappa=1.0, k_target=4)
    assert prob.feasible(sel)


def test_empty_eligible_returns_empty():
    """没有合法候选时必须返回空解而不是抛错。"""
    inst = make_dense_instance("tdrive", "small", n_workers=4, seed=0, index=0)
    cands = build_candidates(inst, k=8, seed=0, lams=(1.0,), n_random=1)
    # theta 极高 → 几乎没有候选满足满意度下界
    prob = make_problem(inst, cands, APrimeConfig(theta=1.5, k_cand=8, budget=80.0))
    if prob.eligible:
        pytest.skip("该实例在 θ=1.5 下仍有合法候选，无法测空集路径")
    for fn in (proportional_round_robin, fair_greedy_quota):
        sel, _ = fn(prob, {}, kappa=1.0, k_target=4)
        assert sel == []
