# -*- coding: utf-8 -*-
"""文献基线对照：公平排序类外部方法 vs 本文 GQC / A′。

    py -3.14 A_prime_followup\\experiments\\run_lit_baselines.py

补的是论文公平口径小节的一个缺口：此前对照全是**自建口径**
（none / person_share / capability_share / least_selected），没有外部文献方法。
本脚本加入四个外部基线：

| 方法 | 来源 | 类别 |
|---|---|---|
| ``mscta`` | MSCTA（空间众包任务分配） | 空间众包 |
| ``caftca`` | CAF-TCA（东华） | 空间众包 |
| ``prop_round_robin`` | 公平排序的比例轮转 | 公平排序 |
| ``fair_greedy_quota`` | Celis et al. (ICALP 2018) 配额上下界 | 公平排序 |

本文方法为 ``a_prime``（无配额贪心，效率上界）与 ``gqc``（比例下界软配额）。

**口径声明**：所有方法共用同一 ``SelectionProblem``（同实例、同 θ、同预算、同
候选池），指标只在合法池内计算；``floor_ok`` 用与 GQC 相同的比例下界定义。
合成偏好、T-Drive 真实轨迹，provenance 逐条记录。
"""

from __future__ import annotations

import json
import os
import sys
import time
from statistics import mean
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))

from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.dense import make_dense_instance  # noqa: E402
from aprime.groups import capability_groups, group_counts, group_shares  # noqa: E402
from aprime.analysis.fairness import fairness_report  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.quota import proportional_floors  # noqa: E402
from aprime.solvers.baselines import mscta_greedy, sa_caftca  # noqa: E402
from aprime.solvers.gqc import gqc_solve  # noqa: E402
from aprime.solvers.greedy import greedy  # noqa: E402
from aprime.solvers.lit_baselines import (  # noqa: E402
    fair_greedy_quota,
    proportional_round_robin,
)

OUT_JSON = os.path.join(HERE, "..", "results", "lit_baselines.json")
OUT_MD = os.path.join(HERE, "..", "results", "lit_baselines.md")

DATASET = "tdrive"
SCALES = ("small", "medium")
SEEDS = (0, 1, 2, 3, 4)
THETAS = (0.0, 0.3, 0.6, 0.9)
KAPPA = 0.8
N_WORKERS = 8
K_CAND = 8


def _gqc_gap(sel, group_of: Dict[str, str]) -> float:
    """名额份额与人数份额的最大偏差；与论文 gqc_gap 同定义。"""
    total = len(sel)
    if total == 0:
        return 0.0
    share = group_shares(group_of)
    cnt = group_counts(sel, group_of)
    return max((abs(cnt.get(g, 0) / total - s) for g, s in share.items()), default=0.0)


def _floor_ok(sel, group_of: Dict[str, str], k0: int) -> bool:
    share = group_shares(group_of)
    floors = proportional_floors(share, k0, KAPPA)
    cnt = group_counts(sel, group_of)
    return all(cnt.get(g, 0) >= int(f) for g, f in floors.items())


def run_cell(scale: str, seed: int, theta: float) -> Dict[str, object]:
    inst = make_dense_instance(DATASET, scale, n_workers=N_WORKERS,
                               seed=seed, index=0)
    cands = build_candidates(inst, k=K_CAND, seed=seed,
                             lams=(1.0, 0.5, 0.0), n_random=2)
    prob = make_problem(inst, cands, APrimeConfig(theta=theta, k_cand=K_CAND))
    group_of = capability_groups(prob, scheme="value")
    k0 = K_CAND

    methods = {}
    for name, fn in (
        ("a_prime", lambda: (greedy(prob)[0], {})),
        ("gqc", lambda: (gqc_solve(prob)[0], {})),
        ("mscta", lambda: (mscta_greedy(prob)[0], {})),
        ("caftca", lambda: (sa_caftca(prob)[0], {})),
        ("prop_round_robin", lambda: proportional_round_robin(
            prob, group_of, kappa=KAPPA, k_target=k0)),
        ("fair_greedy_quota", lambda: fair_greedy_quota(
            prob, group_of, kappa=KAPPA, k_target=k0)),
    ):
        t0 = time.perf_counter()
        try:
            sel, info = fn()
            elapsed = time.perf_counter() - t0
            # 用与论文同一套指标算全，避免只报有利指标造成选择性报告
            rep = fairness_report(prob, sel)
            methods[name] = {
                "coverage": prob.coverage(sel),
                "n_selected": len(sel),
                "feasible": bool(prob.feasible(sel)),
                "floor_ok": _floor_ok(sel, group_of, k0),
                "gap": round(float(_gqc_gap(sel, group_of)), 4),
                "cfi_gap": round(float(rep.get("cfi_gap", 0.0)), 4),
                "exclusion_gap": round(float(rep.get("exclusion_gap", 0.0)), 4),
                "jain_feasible": round(float(rep.get("jain_feasible", 0.0)), 4),
                "seconds": round(elapsed, 4),
                "ok": True,
            }
        except Exception as exc:  # noqa: BLE001
            methods[name] = {"ok": False, "error": repr(exc),
                             "seconds": round(time.perf_counter() - t0, 4)}

    return {"scale": scale, "seed": seed, "theta": theta,
            "n_eligible": len(prob.eligible), "methods": methods}


def main() -> int:
    rows: List[Dict[str, object]] = []
    for scale in SCALES:
        for seed in SEEDS:
            for theta in THETAS:
                rows.append(run_cell(scale, seed, theta))

    names = ("a_prime", "gqc", "mscta", "caftca",
             "prop_round_robin", "fair_greedy_quota")
    agg = {}
    for name in names:
        cells = [r["methods"][name] for r in rows if r["methods"][name].get("ok")]
        failed = len(rows) - len(cells)
        agg[name] = {
            "n_cells": len(cells),
            "n_failed": failed,
            "coverage": round(mean(c["coverage"] for c in cells), 3) if cells else None,
            "gap": round(mean(c["gap"] for c in cells), 4) if cells else None,
            "cfi_gap": round(mean(c["cfi_gap"] for c in cells), 4) if cells else None,
            "exclusion_gap": round(mean(c["exclusion_gap"] for c in cells), 4) if cells else None,
            "jain_feasible": round(mean(c["jain_feasible"] for c in cells), 4) if cells else None,
            "floor_ok_rate": round(mean(1.0 if c["floor_ok"] else 0.0 for c in cells), 4) if cells else None,
            "feasible_rate": round(mean(1.0 if c["feasible"] else 0.0 for c in cells), 4) if cells else None,
            "mean_seconds": round(mean(c["seconds"] for c in cells), 5) if cells else None,
        }

    payload = {
        "provenance": {
            "dataset": DATASET,
            "participants": "real (T-Drive)",
            "preferences": "synthetic",
            "urban_attributes": "synthetic",
        },
        "config": {"scales": list(SCALES), "seeds": list(SEEDS),
                   "thetas": list(THETAS), "kappa": KAPPA,
                   "n_workers": N_WORKERS, "k_cand": K_CAND},
        "aggregate": agg,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = ["# 文献基线对照（公平排序 / 空间众包）", "",
             "同一实例、同 θ、同预算、同候选池；`floor_ok` 用与 GQC 相同的比例下界"
             "（κ=%.1f）。指标与论文 `fairness_report` 完全一致（只在合法池内计算）。"
             "偏好为合成，参与者为 T-Drive 真实轨迹。" % KAPPA, "",
             "| 方法 | 格数 | 失败 | 覆盖 | gqc_gap | cfi_gap | exclusion_gap | "
             "jain_feasible | floor_ok 率 | 可行率 | 平均耗时(s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        a = agg[name]
        lines.append("| %s | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            name, a["n_cells"], a["n_failed"], a["coverage"], a["gap"],
            a["cfi_gap"], a["exclusion_gap"], a["jain_feasible"],
            a["floor_ok_rate"], a["feasible_rate"], a["mean_seconds"]))
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
