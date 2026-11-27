# -*- coding: utf-8 -*-
"""统计工具：描述统计、置信区间、配对检验、效应量与多重比较校正。

论文要求「报告均值、标准差、中位数、95% 置信区间、配对检验和效应量」以及
「多重比较校正」（研究路线 §7-H）。本模块把这些统一成几个纯函数，供各实验脚本
复用，避免每个脚本各写一套、口径不一。

设计取舍：

* 置信区间默认用**配对差的百分位自助法**（对偏态、样本小更稳健），可选 t 区间；
* 配对检验默认 **Wilcoxon 符号秩**（不假设正态），样本太小或全零差时退化为失败；
* 效应量给 **Cohen's d_z**（配对）与 **Cliff's delta**（非参、稳健）两种；
* 多重比较用 **Holm–Bonferroni**，比 Bonferroni 更有功效且仍控制 FWER。
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _clean(values: Sequence[Optional[float]]) -> List[float]:
    return [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]


def describe(values: Sequence[Optional[float]], seed: int = 0,
             n_boot: int = 2000, alpha: float = 0.05) -> dict:
    """均值、样本 SD、中位数、四分位、百分位自助 95% CI。"""
    xs = _clean(values)
    if not xs:
        return {"n": 0}
    arr = np.asarray(xs, float)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    med = float(np.median(arr))
    q1, q3 = (float(np.percentile(arr, 25)), float(np.percentile(arr, 75)))
    lo, hi = bootstrap_ci(xs, seed=seed, n_boot=n_boot, alpha=alpha)
    return {
        "n": len(xs), "mean": round(mean, 4), "sd": round(sd, 4),
        "median": round(med, 4), "q1": round(q1, 4), "q3": round(q3, 4),
        "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
    }


def bootstrap_ci(values: Sequence[float], seed: int = 0, n_boot: int = 2000,
                 alpha: float = 0.05) -> Tuple[float, float]:
    xs = _clean(values)
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(xs)
    boots = sorted(sum(rng.choices(xs, k=n)) / n for _ in range(n_boot))
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (float(lo), float(hi))


def cohens_dz(a: Sequence[Optional[float]], b: Sequence[Optional[float]]) -> float:
    """配对 Cohen's d_z = mean(diff) / sd(diff)。"""
    pairs = [(float(x), float(y)) for x, y in zip(a, b)
             if x is not None and y is not None]
    if len(pairs) < 2:
        return float("nan")
    d = np.asarray([x - y for x, y in pairs], float)
    sd = d.std(ddof=1)
    if sd == 0:
        return float("inf") if d.mean() > 0 else (float("-inf") if d.mean() < 0 else 0.0)
    return float(d.mean() / sd)


def cliffs_delta(a: Sequence[Optional[float]], b: Sequence[Optional[float]]) -> float:
    """Cliff's delta 效应量（非参，范围 [-1, 1]；|δ|<0.147 可忽略，<0.33 小，<0.474 中，否则大）。"""
    xa = _clean(a)
    xb = _clean(b)
    if not xa or not xb:
        return float("nan")
    gt = sum(1 for x in xa for y in xb if x > y)
    lt = sum(1 for x in xa for y in xb if x < y)
    return float((gt - lt) / (len(xa) * len(xb)))


def paired_test(a: Sequence[Optional[float]], b: Sequence[Optional[float]]) -> dict:
    """配对均值差的 Wilcoxon 符号秩检验（退回符号检验），附效应量。

    返回：``n_pairs, mean_diff, median_diff, p_value, test, dz, cliffs_delta``。
    """
    pairs = [(float(x), float(y)) for x, y in zip(a, b)
             if x is not None and y is not None]
    if len(pairs) < 2:
        return {"n_pairs": len(pairs), "test": "insufficient"}
    xa = [p[0] for p in pairs]
    xb = [p[1] for p in pairs]
    diffs = [x - y for x, y in pairs]
    mean_diff = float(np.mean(diffs))
    median_diff = float(np.median(diffs))
    res = {"n_pairs": len(pairs), "mean_diff": round(mean_diff, 4),
           "median_diff": round(median_diff, 4),
           "dz": round(cohens_dz(xa, xb), 4),
           "cliffs_delta": round(cliffs_delta(xa, xb), 4)}
    if all(d == 0 for d in diffs):
        res.update({"test": "all-zero", "p_value": 1.0})
        return res
    try:
        from scipy.stats import wilcoxon

        stat, p = wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
        res.update({"test": "wilcoxon", "stat": float(stat), "p_value": float(p)})
    except Exception:  # noqa: BLE001 — 退回符号检验（样本极小/全零秩）
        nz = [d for d in diffs if d != 0]
        if not nz:
            res.update({"test": "sign", "p_value": 1.0})
            return res
        from scipy.stats import binomtest

        k = sum(1 for d in nz if d > 0)
        p = binomtest(k, len(nz), 0.5).pvalue
        res.update({"test": "sign", "p_value": float(p)})
    return res


def holm_correction(pvals: Dict[str, float], alpha: float = 0.05) -> dict:
    """Holm–Bonferroni 校正。返回每项的校正 p、是否显著、以及被拒绝的假设。"""
    items = [(k, float(p)) for k, p in pvals.items() if p is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, dict] = {}
    prev = 0.0
    rejected: List[str] = []
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        sig = adj < alpha
        out[k] = {"p": round(p, 6), "p_holm": round(adj, 6), "significant": sig}
        if sig:
            rejected.append(k)
    return {"alpha": alpha, "m": m, "items": out, "rejected": rejected}


def effect_label(delta: float) -> str:
    """Cliff's delta 的定性档位（Romano et al. 2006）。"""
    if delta is None or (isinstance(delta, float) and math.isnan(delta)):
        return "n/a"
    a = abs(delta)
    if a < 0.147:
        return "negligible"
    if a < 0.33:
        return "small"
    if a < 0.474:
        return "medium"
    return "large"
