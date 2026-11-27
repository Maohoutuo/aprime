# -*- coding: utf-8 -*-
"""聚类统计与多重比较校正的离线测试。

锁两件事，坏掉都会让论文的显著性主张失真：

1. ``holm_adjust`` 的校正值必须与教科书结果一致（且保持原顺序、保留 None）。
2. ``cluster_paired_stats`` 必须**以 seed 为聚类单位**：同一 seed 下的多个
   cell 先聚合再比较，否则 θ/scale 的重复观测会被当成独立证据，把 p 值压低。
"""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
_EXP = os.path.join(_REPO, "A_prime_followup", "experiments", "analyze_three_model.py")


@pytest.fixture(scope="module")
def mod():
    if not os.path.exists(_EXP):
        pytest.skip("analyze_three_model.py 不在预期位置")
    spec = importlib.util.spec_from_file_location("analyze_three_model_t", _EXP)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_holm_matches_textbook(mod):
    # p = 0.01 / 0.04 / 0.03，m=3，升序 0.01,0.03,0.04 -> 0.03, 0.06, 0.06
    out = mod.holm_adjust([0.01, 0.04, 0.03])
    assert out == pytest.approx([0.03, 0.06, 0.06])


def test_holm_is_monotone_and_capped(mod):
    out = mod.holm_adjust([0.5, 0.6, 0.7])
    assert all(v <= 1.0 for v in out)
    # 校正后不得比原 p 更小
    for raw, adj in zip([0.5, 0.6, 0.7], out):
        assert adj >= raw - 1e-12


def test_holm_preserves_none(mod):
    out = mod.holm_adjust([0.02, None, 0.5])
    assert out[1] is None
    assert out[0] == pytest.approx(0.04)
    assert out[2] == pytest.approx(0.5)


def test_cluster_aggregates_within_seed(mod):
    """同一 seed 的两个 cell 必须先平均，不能变成两个独立观测。"""
    a = {0: [0.9, 0.9], 1: [0.8, 0.8]}
    b = {0: [0.5, 0.5], 1: [0.6, 0.6]}
    st = mod.cluster_paired_stats(a, b, n_boot=2000)
    assert st["n_clusters"] == 2
    assert st["mean_diff"] == pytest.approx(0.3)
    lo, hi = st["ci95_bootstrap"]
    assert lo <= st["mean_diff"] <= hi


def test_cluster_ignores_unpaired_seeds(mod):
    a = {0: [0.9], 1: [0.8], 2: [0.7]}
    b = {0: [0.5], 1: [0.6]}
    st = mod.cluster_paired_stats(a, b, n_boot=1000)
    assert st["n_clusters"] == 2


def test_cluster_handles_empty(mod):
    st = mod.cluster_paired_stats({}, {}, n_boot=100)
    assert st["n_clusters"] == 0
    assert st["mean_diff"] is None


def test_cluster_bootstrap_is_deterministic(mod):
    a = {i: [0.9 - 0.01 * i] for i in range(1)}
    a = {i: [0.9 - 0.01 * i] for i in range(8)}
    b = {i: [0.5 + 0.01 * i] for i in range(8)}
    s1 = mod.cluster_paired_stats(a, b, seed=7, n_boot=500)
    s2 = mod.cluster_paired_stats(a, b, seed=7, n_boot=500)
    assert s1["ci95_bootstrap"] == s2["ci95_bootstrap"]
