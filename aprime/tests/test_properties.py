# -*- coding: utf-8 -*-
"""性质测试：极端输入与不变量（研究路线 §7-A 的 P91/P92/P93，§7-B 的 P98）。

覆盖研究所要求的四类"容易踩空"的极端输入：

* **空候选**：某人的候选池为空（阈值把他筛掉）；
* **零成本**：`steps=0` 的路线（`cost` 计算与 `unit` 归一不能除零）；
* **同覆盖**：多条路线覆盖完全相同的栅格（并列增益，贪心必须仍能前进且不重复选人）；
* **群体只剩一人**：某组只有 1 个合法人（`floor=1` 时可行、`floor=2` 时不可行）。

并核验不变量（P92）：任何方法输出的解都**无重复参与者、不超预算、满意度合法、路线来自候选池**；
以及 P98 的覆盖函数**单调、子模**（增益随集合增大而递减）。
"""

from __future__ import annotations

import os
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.solvers.gqc import GQCParams, gqc_greedy  # noqa: E402
from aprime.solvers.greedy import solve  # noqa: E402


def _cand(wid: str, cells, steps: int, sat: float = 0.9) -> Candidate:
    path = tuple((x, y, 0) for (x, y) in cells) + ((0, 0, 0),) * max(0, steps - len(cells))
    return Candidate(wid=wid, path=path, cells=frozenset(cells),
                     sat=sat, tag="test")


def _problem(cands: List[Candidate], budget: float, theta: float = 0.0,
             kind: str = "steps") -> SelectionProblem:
    return SelectionProblem(
        instance=type("I", (), {"budget": budget, "nx": 8, "ny": 8})(),
        candidates=cands,
        cfg=APrimeConfig(theta=theta, budget=budget, budget_kind=kind, k_cand=12),
    )


def check_invariants(prob: SelectionProblem, sel: List[Candidate]) -> None:
    """P92：输出必须满足的四条硬约束。"""
    wids = [c.wid for c in sel]
    assert len(wids) == len(set(wids)), "重复参与者"
    assert prob.cost(sel) <= prob.budget + 1e-9, "超预算"
    for c in sel:
        assert prob.is_eligible(c), "满意度违规"
        assert c in prob.candidates, "路线不在候选池"


def test_empty_candidates_and_zero_cost():
    # w1 无候选；w2 零成本；w3 正常
    cands = [_cand("w2", [(0, 0)], 0), _cand("w3", [(1, 1), (1, 2)], 2)]
    prob = _problem(cands, budget=5.0)
    sel, _ = solve(prob, with_ls=True)
    check_invariants(prob, sel)
    assert "w2" in [c.wid for c in sel]      # 零成本必能被选
    sel_g, info_g = gqc_greedy(prob, GQCParams(kappa=1.0, target_k=2))
    check_invariants(prob, sel_g)


def test_identical_coverage_routes():
    # 三条路线覆盖完全相同 → 增益并列，算法不能死循环或重复选同一人
    cells = [(0, 0), (0, 1), (1, 0)]
    cands = [_cand("w1", cells, 3), _cand("w2", cells, 3), _cand("w3", cells, 3)]
    prob = _problem(cands, budget=4.0)
    sel, _ = solve(prob, with_ls=True)
    check_invariants(prob, sel)
    # 至多选一条（覆盖已满，再选增益为 0）
    assert len(sel) <= 1
    assert prob.coverage(sel) == 3


def test_single_member_group_feasibility():
    # 仅 w1 属于组 A（用 group_of 表达），floor=1 可行、floor=2 不可行
    from aprime.analysis import diagnostics as D
    from aprime.quota import QuotaSpec

    cands = [_cand("w1", [(0, 0)], 1), _cand("w2", [(1, 1)], 1)]
    prob = _problem(cands, budget=2.0)
    group_of = {"w1": "A", "w2": "B"}
    spec1 = QuotaSpec(lower={"A": 1, "B": 1})
    assert D.diagnose(prob, spec1, group_of, explain=False).feasible
    spec2 = QuotaSpec(lower={"A": 2})
    assert not D.diagnose(prob, spec2, group_of, explain=False).feasible


def test_empty_eligible_workers():
    # θ 把所有路线都筛掉 → 空可行域
    cands = [_cand("w1", [(0, 0)], 1, sat=0.1)]
    prob = _problem(cands, budget=5.0, theta=0.9)
    assert prob.eligible == []
    sel, _ = solve(prob, with_ls=True)
    assert sel == []
    check_invariants(prob, sel)


def test_coverage_monotone_submodular():
    """P98：覆盖函数 f(S)=|∪ cells| 单调且子模。"""
    cands = [_cand("w1", [(0, 0), (0, 1)], 2),
             _cand("w2", [(0, 1), (1, 1)], 2),
             _cand("w3", [(2, 2)], 1)]
    prob = _problem(cands, budget=10.0)
    import itertools

    for r in (1, 2):
        for S in itertools.combinations(cands, r):
            fS = prob.coverage(list(S))
            for c in cands:
                if c in S:
                    continue
                # 单调：加元素不减少覆盖
                assert prob.coverage(list(S) + [c]) >= fS
            # 子模：对 S ⊆ T，marginal(S,c) ≥ marginal(T,c)
            for T in itertools.combinations(cands, r + 1):
                if not set(S).issubset(set(T)):
                    continue
                for c in cands:
                    if c in T:
                        continue
                    assert prob.marginal(list(S), c) >= prob.marginal(list(T), c)