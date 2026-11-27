# -*- coding: utf-8 -*-
"""三模型全量结果的统计分析（含"补齐混淆"检验）。

    py -3.14 A_prime_followup\\experiments\\analyze_three_model.py

回答三个问题，每个都必须能被结果否证：

1. **模型间差异是否显著**：同一 (scale, θ, seed) 上三个模型用同一实例，属配对设计，
   故做配对差分 + 配对 t 检验（有 scipy 则报 p 值，无则报 t 与 95%CI）。
2. **命中率是否被"补齐"虚高**：``select_candidates`` 在 LLM 少选时按满意度降序补齐，
   而 OPT 路线通常满意度高，补齐可能顺带把 OPT 路线带进来。故把每格按
   "该种子是否发生过补齐"切成两组，分别报命中率。若差异悬殊，说明原始
   hit_rate 混入了补齐效应，论文中不能把差距全部归给模型能力。
3. **重试路径是否被真实触发**：本次全量跑 ``failure_rate`` 与
   ``n_parse_retries_total`` 若全为 0，说明新加重试逻辑只有单测覆盖、
   生产路径未实际走到——必须如实写进论文，不能宣称"已验证鲁棒"。
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from statistics import mean, stdev
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, "aprime", "results", "llm_three_model_nopad")
STEM = os.path.join(BASE, "llm_three_model_nopad_analysis")

MODELS = [
    "deepseek-ai/DeepSeek-V4-Flash",
    "deepseek-ai/DeepSeek-V3.2",
    "Qwen/Qwen3.8-27B",
]
SCALES = ["small", "medium"]
THETAS = ["0", "0.15", "0.3", "0.45", "0.6"]
SEEDS = 30


def safe(model: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model)


def cell_path(scale: str, theta: str, model: str) -> str:
    return os.path.join(BASE, f"{scale}_theta{theta}",
                        f"llm_candidates_tdrive_{scale}_n{SEEDS}_llm{safe(model)}_coverage.json")


def load_cells() -> Dict[Tuple[str, str, str], dict]:
    out = {}
    for s in SCALES:
        for t in THETAS:
            for m in MODELS:
                p = cell_path(s, t, m)
                if os.path.exists(p):
                    with open(p, encoding="utf-8") as fh:
                        out[(s, t, m)] = json.load(fh)
    return out


def per_seed_hitrate(d: dict) -> Dict[int, float]:
    """seed -> hit_rate（只取 llm 模式）。"""
    out = {}
    for r in d.get("rows", []):
        if r.get("exp") == "E4.2" and r.get("mode") == "llm" and r.get("hit_rate") is not None:
            out[int(r["seed"])] = float(r["hit_rate"])
    return out


def per_seed_padding(d: dict) -> Dict[int, int]:
    """seed -> 该种子下发生补齐的选择次数。"""
    out: Dict[int, int] = {}
    for r in d.get("llm", {}).get("audit", []):
        s = int(r.get("seed", -1))
        out[s] = out.get(s, 0) + (1 if (r.get("n_padded") or 0) > 0 else 0)
    return out


def per_seed_unpadded(d: dict) -> Dict[int, Optional[float]]:
    """seed -> 纯 LLM 命中率（只用无需补齐的选择；无此类选择则该种子为 None）。"""
    out: Dict[int, Optional[float]] = {}
    for r in d.get("rows", []):
        if r.get("exp") == "E4.2" and r.get("mode") == "llm":
            out[int(r["seed"])] = r.get("hit_rate_unpadded")
    return out


def unpadded_counts(d: dict) -> Tuple[int, int]:
    """返回 (无需补齐的选择数, 需要补齐的选择数)，跨该 cell 全部种子。"""
    nu = sum(int(r.get("n_unpadded_sel") or 0) for r in d.get("rows", [])
             if r.get("exp") == "E4.2" and r.get("mode") == "llm")
    np_ = sum(int(r.get("n_padded_sel") or 0) for r in d.get("rows", [])
              if r.get("exp") == "E4.2" and r.get("mode") == "llm")
    return nu, np_


def paired_stats(a: List[float], b: List[float]) -> dict:
    """配对差分 a-b 的均值、标准差、t 与 95%CI（不假设 scipy 存在）。"""
    assert len(a) == len(b) and a, "配对样本长度必须一致且非空"
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    mu = mean(d)
    sd = stdev(d) if n > 1 else 0.0
    if n > 1 and sd > 0:
        se = sd / math.sqrt(n)
        t = mu / se
        half = 1.96 * se
    else:
        t, half = float("nan"), float("nan")
    p_approx: Optional[float] = None
    if n > 1 and sd > 0:
        try:
            from scipy import stats  # type: ignore
            p_approx = float(stats.ttest_rel(a, b).pvalue)
        except Exception:
            p_approx = None
    return {"n": n, "mean_diff": mu, "sd": sd, "t": t,
            "ci95": (mu - half, mu + half), "p": p_approx, "diffs": d}


def cluster_paired_stats(values_a: Dict[int, List[float]],
                         values_b: Dict[int, List[float]],
                         seed: int = 20260616, n_boot: int = 20000) -> dict:
    """按 seed 聚类后做配对检验，避免把 θ/scale 重复观测当独立样本。

    每个 seed 先在所有可用 (scale, theta) cell 上取模型均值，再对 seed 均值做
    配对 t 检验。bootstrap 以 seed 为重采样单位，CI 不会把同一 seed 的重复 cell
    当成额外独立证据。
    """
    common = sorted(set(values_a) & set(values_b))
    diffs = [mean(values_a[s]) - mean(values_b[s]) for s in common
             if values_a[s] and values_b[s]]
    n = len(diffs)
    if not diffs:
        return {"n_clusters": 0, "mean_diff": None, "ci95": [None, None],
                "p_cluster_t": None, "diffs": []}
    mu = mean(diffs)
    sd = stdev(diffs) if n > 1 else 0.0
    t_val = p_val = None
    if n > 1 and sd > 0:
        try:
            from scipy import stats  # type: ignore
            result = stats.ttest_1samp(diffs, 0.0)
            t_val, p_val = float(result.statistic), float(result.pvalue)
        except Exception:
            pass
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    arr = np.asarray(diffs, dtype=np.float64)
    for i in range(n_boot):
        boot[i] = rng.choice(arr, size=n, replace=True).mean()
    ci = np.quantile(boot, [0.025, 0.975]).tolist()
    return {"n_clusters": n, "mean_diff": mu, "sd": sd, "t_cluster": t_val,
            "p_cluster_t": p_val, "ci95_bootstrap": ci, "diffs": diffs}


def holm_adjust(pvalues: List[Optional[float]]) -> List[Optional[float]]:
    """Holm-Bonferroni adjusted p-values, preserving None entries."""
    valid = [(i, p) for i, p in enumerate(pvalues) if p is not None]
    valid.sort(key=lambda item: item[1])
    adjusted: List[Optional[float]] = [None] * len(pvalues)
    running = 0.0
    m = len(valid)
    for rank, (idx, p) in enumerate(valid):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[idx] = running
    return adjusted


def tost_equivalence(diffs: List[float], margin: float) -> Optional[dict]:
    """TOST 等价性检验：能否宣称 |均值差| < margin。

    配对 t 检验不显著 ≠ 等价。要主张两个模型"没有实质差异"，必须用等价检验：
    同时拒绝 mu <= -margin 与 mu >= margin，才可说在 margin 内等价。
    """
    n = len(diffs)
    if n < 2:
        return None
    mu = mean(diffs)
    sd = stdev(diffs)
    if sd <= 0:
        return None
    try:
        from scipy import stats  # type: ignore
    except Exception:
        return None
    se = sd / math.sqrt(n)
    p_lower = float(stats.t.sf((mu + margin) / se, n - 1))
    p_upper = float(stats.t.cdf((mu - margin) / se, n - 1))
    return {"margin": margin, "p_lower": p_lower, "p_upper": p_upper,
            "p_tost": max(p_lower, p_upper)}


def main() -> int:
    cells = load_cells()
    if not cells:
        print("没有找到结果文件，先跑 run_three_model_sweep.py")
        return 1

    # ---------------- 1. 每模型汇总 ----------------
    per_model: Dict[str, dict] = {}
    for m in MODELS:
        hr, rt, pad_rate, missing = [], [], [], []
        unpadded_hits, unpadded_n = 0, 0
        padded_choices, total_choices = 0, 0
        underfill_num, underfill_den, mean_k_acc = 0.0, 0, 0.0
        for s in SCALES:
            for t in THETAS:
                d = cells.get((s, t, m))
                if d is None:
                    missing.append((s, t))
                    continue
                hs = per_seed_hitrate(d)
                if hs:
                    hr.append(mean(hs.values()))
                for r in d.get("rows", []):
                    if r.get("exp") == "E4.2" and r.get("mode") == "llm":
                        rt.append(float(r["ratio"]))
                        # 优先用整数命中数；旧结果没有该字段时退回按比率反推
                        nsel = int(r.get("n_unpadded_sel") or 0)
                        hit = r.get("n_unpadded_hits")
                        if hit is None and r.get("hit_rate_unpadded") is not None:
                            hit = int(round(float(r["hit_rate_unpadded"]) * nsel))
                        unpadded_hits += int(hit or 0)
                        unpadded_n += nsel
                        padded_choices += int(r.get("n_padded_sel") or 0)
                        total_choices += nsel + int(r.get("n_padded_sel") or 0)
                aud = d.get("llm", {}).get("audit", [])
                if aud:
                    pad_rate.append(sum(1 for r in aud if (r.get("n_padded") or 0) > 0) / len(aud))
                    underfill_den += len(aud)
                    underfill_num += sum(1 for r in aud if (r.get("k_shortfall") or 0) > 0)
                    mean_k_acc += sum(int(d.get("k", 4)) - int(r.get("k_shortfall") or 0)
                                       for r in aud)
        per_model[m] = {
            "n_cells": len(hr),
            "hit_rate_mean": round(mean(hr), 4) if hr else None,
            "hit_rate_sd_across_cells": round(stdev(hr), 4) if len(hr) > 1 else None,
            "ratio_mean": round(mean(rt), 4) if rt else None,
            "padding_rate": round(mean(pad_rate), 4) if pad_rate else None,
            "hit_rate_unpadded_micro": round(unpadded_hits / unpadded_n, 4) if unpadded_n else None,
            "n_unpadded_selections": unpadded_n,
            "n_padded_selections": padded_choices,
            "padding_selection_rate": round(padded_choices / total_choices, 4) if total_choices else None,
            "underfill_rate": round(underfill_num / underfill_den, 4) if underfill_den else None,
            "mean_k_returned": round(mean_k_acc / underfill_den, 4) if underfill_den else None,
            "missing_cells": missing,
        }

    # ---------------- 2. 配对比较（同 scale/θ/seed） ----------------
    pairs = [
        ("deepseek-ai/DeepSeek-V4-Flash", "deepseek-ai/DeepSeek-V3.2"),
        ("deepseek-ai/DeepSeek-V4-Flash", "Qwen/Qwen3.8-27B"),
        ("deepseek-ai/DeepSeek-V3.2", "Qwen/Qwen3.8-27B"),
    ]
    comparisons = []
    comparisons_clustered = []
    for ma, mb in pairs:
        xs, ys, keys = [], [], []
        cluster_a: Dict[int, List[float]] = defaultdict(list)
        cluster_b: Dict[int, List[float]] = defaultdict(list)
        for s in SCALES:
            for t in THETAS:
                da, db = cells.get((s, t, ma)), cells.get((s, t, mb))
                if da is None or db is None:
                    continue
                ha, hb = per_seed_hitrate(da), per_seed_hitrate(db)
                for seed in sorted(set(ha) & set(hb)):
                    xs.append(ha[seed])
                    ys.append(hb[seed])
                    keys.append((s, t, seed))
                    cluster_a[seed].append(ha[seed])
                    cluster_b[seed].append(hb[seed])
        if not xs:
            continue
        st = paired_stats(xs, ys)
        comparisons.append({
            "a": ma, "b": mb, "n_pairs": st["n"],
            "mean_diff": round(st["mean_diff"], 4),
            "sd": round(st["sd"], 4),
            "t": round(st["t"], 3) if st["t"] == st["t"] else None,
            "ci95_low": round(st["ci95"][0], 4) if st["ci95"][0] == st["ci95"][0] else None,
            "ci95_high": round(st["ci95"][1], 4) if st["ci95"][1] == st["ci95"][1] else None,
            "p_ttest_rel": round(st["p"], 5) if st["p"] is not None else None,
            "n_pos": sum(1 for x in st["diffs"] if x > 1e-9),
            "n_neg": sum(1 for x in st["diffs"] if x < -1e-9),
            "n_tie": sum(1 for x in st["diffs"] if abs(x) <= 1e-9),
        })
        cl = cluster_paired_stats(cluster_a, cluster_b)
        tost = tost_equivalence(cl["diffs"], 0.05)
        comparisons_clustered.append({
            "a": ma, "b": mb, "n_clusters": cl["n_clusters"],
            "mean_diff": round(cl["mean_diff"], 4),
            "ci95_low": round(cl["ci95_bootstrap"][0], 4),
            "ci95_high": round(cl["ci95_bootstrap"][1], 4),
            "p_cluster_t": round(cl["p_cluster_t"], 6) if cl["p_cluster_t"] is not None else None,
            "p_wilcoxon": (round(float(__import__("scipy").stats.wilcoxon(cl["diffs"]).pvalue), 6)
                           if any(abs(x) > 1e-12 for x in cl["diffs"]) else 1.0),
            "tost_margin_0.05_p": round(tost["p_tost"], 6) if tost else None,
            "equivalent_within_0.05": bool(tost and tost["p_tost"] < 0.05),
            "n_pos": sum(1 for x in cl["diffs"] if x > 1e-9),
            "n_neg": sum(1 for x in cl["diffs"] if x < -1e-9),
            "n_tie": sum(1 for x in cl["diffs"] if abs(x) <= 1e-9),
        })

    # Primary family: 3 pre-specified model-pair contrasts, Holm correction.
    adjusted = holm_adjust([c["p_cluster_t"] for c in comparisons_clustered])
    for c, p_adj in zip(comparisons_clustered, adjusted):
        c["p_cluster_t_holm"] = round(p_adj, 6) if p_adj is not None else None

    # ---------------- 2b. 配对比较：纯 LLM 命中率（双方都不补齐的种子） ----------------
    comparisons_unpadded = []
    for ma, mb in pairs:
        xs, ys = [], []
        for s in SCALES:
            for t in THETAS:
                da, db = cells.get((s, t, ma)), cells.get((s, t, mb))
                if da is None or db is None:
                    continue
                ua, ub = per_seed_unpadded(da), per_seed_unpadded(db)
                for seed in sorted(set(ua) & set(ub)):
                    va, vb = ua[seed], ub[seed]
                    if va is None or vb is None:
                        continue
                    xs.append(float(va))
                    ys.append(float(vb))
        if len(xs) < 3:
            comparisons_unpadded.append({
                "a": ma, "b": mb, "n_pairs": len(xs),
                "note": "可用配对样本不足（至少一方几乎总是需要补齐）",
            })
            continue
        st = paired_stats(xs, ys)
        comparisons_unpadded.append({
            "a": ma, "b": mb, "n_pairs": st["n"],
            "mean_diff": round(st["mean_diff"], 4),
            "t": round(st["t"], 3) if st["t"] == st["t"] else None,
            "p_ttest_rel": round(st["p"], 5) if st["p"] is not None else None,
            "n_pos": sum(1 for x in st["diffs"] if x > 1e-9),
            "n_neg": sum(1 for x in st["diffs"] if x < -1e-9),
        })

    # ---------------- 3. 补齐混淆检验 ----------------
    padding_effect = []
    for m in MODELS:
        clean, dirty = [], []
        for s in SCALES:
            for t in THETAS:
                d = cells.get((s, t, m))
                if d is None:
                    continue
                hs = per_seed_hitrate(d)
                ps = per_seed_padding(d)
                for seed, hv in hs.items():
                    if ps.get(seed, 0) == 0:
                        clean.append(hv)
                    else:
                        dirty.append(hv)
        padding_effect.append({
            "model": m,
            "n_seed_no_padding": len(clean),
            "hit_rate_no_padding": round(mean(clean), 4) if clean else None,
            "n_seed_with_padding": len(dirty),
            "hit_rate_with_padding": round(mean(dirty), 4) if dirty else None,
            "delta": (round(mean(dirty) - mean(clean), 4)
                      if clean and dirty else None),
        })

    # ---------------- 4. 重试路径是否被真实触发 ----------------
    retry_seen = {"failure_rate_nonzero": 0, "parse_retries_total": 0, "cells": 0}
    for d in cells.values():
        retry_seen["cells"] += 1
        L = d.get("llm", {})
        if (L.get("failure_rate") or 0) > 0:
            retry_seen["failure_rate_nonzero"] += 1
        retry_seen["parse_retries_total"] += int(L.get("n_parse_retries_total") or 0)

    payload = {
        "source": "aprime/results/llm_three_model/*",
        "design": f"scale∈{SCALES} × θ∈{THETAS} × {SEEDS} seeds × 20 workers，配对设计",
        "per_model": per_model,
        "paired_comparisons": comparisons,
        "paired_comparisons_clustered": comparisons_clustered,
        "paired_comparisons_unpadded": comparisons_unpadded,
        "padding_effect": padding_effect,
        "retry_activation": retry_seen,
    }
    with open(STEM + ".json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    # ---------------- markdown ----------------
    def f4(v):
        return "—" if v is None else f"{v:.4f}"

    L = [
        "# 三模型全量结果的统计分析", "",
        f"设计：{payload['design']}。三个模型在同一 (scale, θ, seed) 上使用**同一实例**，"
        "故模型间比较是配对比较。", "",
        "## 1. 每模型汇总（跨 10 个 cell 平均）", "",
        "| 模型 | cell 数 | hit_rate 均值 | 跨 cell 标准差 | 近似比均值 | 补齐发生率 | 纯 LLM hit_rate | 纯 LLM 选择数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, v in per_model.items():
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            m, v["n_cells"], f4(v["hit_rate_mean"]),
            f4(v["hit_rate_sd_across_cells"]), f4(v["ratio_mean"]),
            f4(v["padding_rate"]), f4(v["hit_rate_unpadded_micro"]),
            v["n_unpadded_selections"]))

    L += ["", "## 2. 配对比较（同一 scale/θ/seed 上逐对比）", "",
          "| 对比 | 配对数 | 均值差 | t | 95%CI | p(配对t) | 正/负/平 |",
          "|---|---:|---:|---:|---|---:|---|"]
    for c in comparisons:
        if c["ci95_low"] is None:
            ci = "—"
        else:
            ci = "[{:.4f}, {:.4f}]".format(c["ci95_low"], c["ci95_high"])
        t_txt = "—" if c["t"] is None else "{:.2f}".format(c["t"])
        p_txt = "—" if c["p_ttest_rel"] is None else "{:.4f}".format(c["p_ttest_rel"])
        L.append("| {} − {} | {} | {:+.4f} | {} | {} | {} | {}/{}/{} |".format(
            c["a"], c["b"], c["n_pairs"], c["mean_diff"], t_txt, ci, p_txt,
            c["n_pos"], c["n_neg"], c["n_tie"]))

    L += ["", "## 2a. 按 seed 聚类的主检验（推荐报告）", "",
          "同一 seed 下的 10 个 scale×θ cell 先取均值，再以 seed 为独立聚类单位；"
          "bootstrap 也按 seed 重采样。三组预先指定的模型对比使用 Holm-Bonferroni 校正。", "",
          "| 对比 | seed 聚类数 | 均值差 | 95% bootstrap CI | t 检验 p | Holm p | Wilcoxon p | TOST(±0.05) p | 判定 |",
          "|---|---:|---:|---|---:|---:|---:|---:|---|"]
    for c in comparisons_clustered:
        ci = "[{:.4f}, {:.4f}]".format(c["ci95_low"], c["ci95_high"])
        sig = (c["p_cluster_t_holm"] is not None and c["p_cluster_t_holm"] < 0.05)
        eq = c["equivalent_within_0.05"]
        verdict = "差异显著" if sig else ("±0.05 内等价" if eq else "无法判定")
        L.append("| {} − {} | {} | {:+.4f} | {} | {} | {} | {} | {} | {} |".format(
            c["a"], c["b"], c["n_clusters"], c["mean_diff"], ci,
            c["p_cluster_t"] if c["p_cluster_t"] is not None else "—",
            c["p_cluster_t_holm"] if c["p_cluster_t_holm"] is not None else "—",
            c["p_wilcoxon"] if c["p_wilcoxon"] is not None else "—",
            c["tost_margin_0.05_p"] if c["tost_margin_0.05_p"] is not None else "—",
            verdict))

    L += ["", "## 2b. 纯 LLM 命中率的配对比较", "",
          "仅纳入双方在该 seed 都无需 fallback 补齐的配对；样本不足时不做显著性判断。", "",
          "| 对比 | 配对数 | 均值差 | t | p(配对t) | 正/负 |",
          "|---|---:|---:|---:|---:|---:|"]
    for c in comparisons_unpadded:
        if "note" in c:
            L.append("| {} − {} | {} | — | — | — | {} |".format(
                c["a"], c["b"], c["n_pairs"], c["note"]))
        else:
            L.append("| {} − {} | {} | {:+.4f} | {} | {} | {}/{} |".format(
                c["a"], c["b"], c["n_pairs"], c["mean_diff"],
                c["t"], c["p_ttest_rel"] if c["p_ttest_rel"] is not None else "—",
                c["n_pos"], c["n_neg"]))

    L += ["", "## 3. 补齐混淆检验", "",
          "把每格按「该种子是否发生过补齐」切成两组。若 `有补齐` 组明显高于 `无补齐` 组，"
          "说明原始 hit_rate 里混入了补齐效应——补齐按满意度降序，容易顺带把 OPT 路线塞进来。", "",
          "| 模型 | 无补齐种子数 | 无补齐 hit_rate | 有补齐种子数 | 有补齐 hit_rate | 差值 |",
          "|---|---:|---:|---:|---:|---:|"]
    for p in padding_effect:
        delta_txt = "—" if p["delta"] is None else "{:+.4f}".format(p["delta"])
        L.append("| {} | {} | {} | {} | {} | {} |".format(
            p["model"], p["n_seed_no_padding"], f4(p["hit_rate_no_padding"]),
            p["n_seed_with_padding"], f4(p["hit_rate_with_padding"]), delta_txt))

    L += ["", "## 4. 重试路径是否被真实触发", "",
          f"共 {retry_seen['cells']} 个 cell；`failure_rate > 0` 的 cell 有 "
          f"**{retry_seen['failure_rate_nonzero']}** 个；`n_parse_retries_total` 合计 "
          f"**{retry_seen['parse_retries_total']}**。", ""]

    L += ["## 5. 结论与不可宣称的部分", ""]
    big = [c for c in comparisons if c["mean_diff"] > 0]
    L += [
        f"* 配对比较显示：{len(big)}/{len(comparisons)} 组对比中前者命中率更高，"
        "方向一致性与幅度见上表；**若某组 95%CI 跨 0，则该组差异不能宣称显著**。",
        "* `padding_rate` 一栏必须与 hit_rate 一起报：补齐越多的模型，其 hit_rate 越可能被抬高。",
        "* 若第 4 节的重试计数全为 0，则只能写「重试逻辑已由单元测试覆盖」，"
        "**不能**写「已在真实负载下验证鲁棒性」。",
        "* 三个模型的近似比接近，这与定理 3 的结构一致：近似比主要由命中率与"
        "覆盖结构决定，而非模型的绝对质量。",
        "",
    ]
    with open(STEM + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    print(json.dumps(payload["per_model"], ensure_ascii=False, indent=2))
    print()
    for c in comparisons:
        print(f"{c['a']} - {c['b']}: diff={c['mean_diff']:+.4f} "
              f"t={c['t']} p={c['p_ttest_rel']} "
              f"(+{c['n_pos']}/-{c['n_neg']}/={c['n_tie']})")
    print()
    for p in padding_effect:
        print(f"{p['model']}: clean={p['hit_rate_no_padding']} "
              f"({p['n_seed_no_padding']}) padded={p['hit_rate_with_padding']} "
              f"({p['n_seed_with_padding']}) delta={p['delta']}")
    print(f"\nretry activation: {retry_seen}")
    print(f"\nwrote {STEM}.json\nwrote {STEM}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
