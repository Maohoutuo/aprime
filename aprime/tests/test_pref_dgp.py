# -*- coding: utf-8 -*-
"""合成偏好总体（潜类 Dirichlet DGP）的离线测试。

守住两条容易被悄悄破坏的性质：
1. 抽样出的偏好向量必须是合法概率单纯形（和为 1、非负）。
2. φ̂ 必须随 κ **单调**——这是本路线唯一能主张的验证，坏了整条论证就空了。

注意：单调性只在样本量足够时成立（κ 大时 φ̂ 会触到由类均值相似度决定的上限，
n 小时分辨率不足会出现并列）。故此处固定 n=200，等价于脚本 `--n-workers 200`。
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aprime  # noqa: F401,E402

_EXP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "experiments", "gen_pref_population.py")
_spec = importlib.util.spec_from_file_location("gen_pref_population", _EXP)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)  # noqa: E402


def test_sampled_prefs_are_simplex():
    prefs = [p for _, p in gen.sample_prefs(50, kappa=5.0,
                                            shares=gen.CLASS_SHARES["uniform"], seed=0)]
    assert len(prefs) == 50
    for p in prefs:
        assert p.shape == (6,)
        assert np.all(p >= 0.0)
        assert abs(float(p.sum()) - 1.0) < 1e-9


def test_sampling_is_deterministic():
    a = gen.sample_prefs(20, 5.0, gen.CLASS_SHARES["uniform"], seed=7)
    b = gen.sample_prefs(20, 5.0, gen.CLASS_SHARES["uniform"], seed=7)
    assert [c for c, _ in a] == [c for c, _ in b]
    assert all(np.allclose(p, q) for (_, p), (_, q) in zip(a, b))


def test_phi_is_strictly_increasing_in_kappa_at_large_n():
    """n=200 时 φ̂ 应对 κ 严格单调（Spearman=1）。"""
    kappas = [1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0, 500.0]
    seq = []
    for k in kappas:
        prefs = [p for _, p in gen.sample_prefs(200, k, gen.CLASS_SHARES["uniform"], seed=0)]
        seq.append(gen.phi_of(prefs)["phi_cos"])
    assert all(seq[i] < seq[i + 1] for i in range(len(seq) - 1)), \
        "φ̂ 未随 κ 严格单调：%r" % (seq,)


def test_phi_is_bounded_by_one():
    prefs = [p for _, p in gen.sample_prefs(200, 500.0,
                                            gen.CLASS_SHARES["uniform"], seed=1)]
    v = gen.phi_of(prefs)["phi_cos"]
    assert -1.0 <= v <= 1.0
    # 上限应明显小于 1：5 个类均值彼此不平行，φ̂ 不可能趋近 1
    assert v < 0.9


def test_tv_mean_decreases_in_kappa():
    prev = None
    for k in (1.0, 10.0, 100.0):
        prefs = [p for _, p in gen.sample_prefs(200, k, gen.CLASS_SHARES["uniform"], seed=0)]
        cur = gen.tv_mean(prefs)
        if prev is not None:
            assert cur < prev, "真异质性 TV 未随 κ 下降"
        prev = cur


def test_build_dgp_profiles_covers_all_workers():
    """画像必须覆盖实例里每个 worker，且密度落在单纯形上。"""
    from aprime.dense import make_dense_instance
    inst = make_dense_instance("tdrive", "small", n_workers=12, seed=0, index=0)
    profs = gen.build_dgp_profiles(inst, kappa=25.0,
                                   shares=gen.CLASS_SHARES["uniform"], seed=0)
    assert set(profs) == {w.wid for w in inst.workers}
    for p in profs.values():
        assert abs(float(np.asarray(p.pref).sum()) - 1.0) < 1e-9
        assert p.archetype.startswith("synthetic_dgp:")
