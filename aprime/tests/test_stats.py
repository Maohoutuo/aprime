# -*- coding: utf-8 -*-
"""统计工具单元测试（研究路线 §7-H 要求的统计口径）。"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aprime.analysis import stats  # noqa: E402


def test_describe_basic():
    d = stats.describe([1.0, 2.0, 3.0, 4.0, 5.0])
    assert d["n"] == 5
    assert abs(d["mean"] - 3.0) < 1e-9
    assert abs(d["median"] - 3.0) < 1e-9
    assert d["sd"] > 0
    assert d["ci95_low"] <= d["mean"] <= d["ci95_high"]


def test_describe_drops_none():
    d = stats.describe([1.0, None, 3.0, None])
    assert d["n"] == 2


def test_paired_test_detects_shift():
    a = [10, 11, 12, 13, 14, 15, 16]
    b = [1, 2, 3, 4, 5, 6, 7]
    r = stats.paired_test(a, b)
    assert r["n_pairs"] == 7
    assert r["mean_diff"] == 9.0
    assert r["p_value"] < 0.05
    assert r["test"] == "wilcoxon"
    assert r["dz"] > 0


def test_paired_test_all_zero():
    r = stats.paired_test([3, 3, 3], [3, 3, 3])
    assert r["test"] == "all-zero"
    assert r["p_value"] == 1.0


def test_cliffs_delta_extremes():
    assert stats.cliffs_delta([5, 6, 7], [1, 2, 3]) == 1.0
    assert stats.cliffs_delta([1, 2, 3], [5, 6, 7]) == -1.0
    assert stats.cliffs_delta([2, 2], [2, 2]) == 0.0


def test_holm_correction():
    res = stats.holm_correction({"a": 0.001, "b": 0.02, "c": 0.5})
    assert res["m"] == 3
    # a 校正后 = 3*0.001 = 0.003 仍显著
    assert res["items"]["a"]["significant"]
    # c 校正后 = 0.5*1 = 0.5 不显著
    assert not res["items"]["c"]["significant"]
    # 校正后 p 不小于原始 p
    assert res["items"]["b"]["p_holm"] >= res["items"]["b"]["p"]


def test_effect_label():
    assert stats.effect_label(0.05) == "negligible"
    assert stats.effect_label(0.2) == "small"
    assert stats.effect_label(0.4) == "medium"
    assert stats.effect_label(0.8) == "large"