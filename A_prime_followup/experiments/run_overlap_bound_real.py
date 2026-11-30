r"""在真实 T-Drive 重叠分组上验证 H_Δ / Γ / 2Δ 三个条件性界。

    py -3.14 A_prime_followup\experiments\run_overlap_bound_real.py

与 run_overlap_real.py 用同一套真实轨迹 + 重叠标签构造（capability tier × 空间半区），
每人属于 1 个 capability 组 + 1 个 region 组（故 Δ=2、Γ=该组人数），但这里做的是
**界是否成立**的验证，而不是预算假阴性：

* greedy_bounded_overlap_cover：cost ≤ H_Δ·OPT；
* lp_rounding_frequency：cost ≤ Γ·LP*，且必须全覆盖；
* lp_rounding_bounded：cost ≤ 2Δ·LP*（或 Γ≤Δ 时的 Δ·LP*）；
* lp_rounding_best：cost ≤ min(Γ,2Δ)·LP*。

关键看两点：(a) 频率舍入是否在真实实例上全覆盖；(b) 是否有任何界被违反
（若有，则是实现 bug 或命题假设被破坏）。
"""

from __future__ import annotations

import json
import os
import sys
from statistics import mean
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))

from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.dense import make_dense_instance  # noqa: E402
from aprime.groups import capability_groups  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from aprime.solvers.overlap_approx import (  # noqa: E402
    exact_min_cost,
    greedy_bounded_overlap_cover,
    lp_rounding_best,
    lp_rounding_bounded,
    lp_rounding_frequency,
)

DATASET = "tdrive"
SCALE = "small"
N_WORKERS = 60
K = 12
THETAS = (0.3, 0.6, 0.9)
INSTANCES = 5
GRID_SIZE = 32

OUT_JSON = os.path.join(HERE, "..", "results", "overlap_bound_real.json")
OUT_MD = os.path.join(HERE, "..", "results", "overlap_bound_real.md")


def run_one(theta: float, idx: int) -> dict:
    inst = make_dense_instance(dataset=DATASET, scale=SCALE, n_workers=N_WORKERS,
                               source="tdrive", index=idx)
    cands = build_candidates(inst, k=K, seed=5000 + idx)
    problem = make_problem(inst, cands,
                           APrimeConfig(theta=theta, k_cand=K,
                                        budget=1e9, budget_kind="steps"))
    capability = capability_groups(problem, scheme="value")
    by_worker: Dict[str, list] = {}
    for c in problem.eligible:
        by_worker.setdefault(c.wid, []).append(c)

    group_of: Dict[str, tuple] = {}
    for wid, routes in by_worker.items():
        cap = capability.get(wid)
        if cap is None:
            continue
        xs = [x for c in routes for x, _ in c.cells]
        mean_x = sum(xs) / len(xs) if xs else (GRID_SIZE - 1) / 2
        region = "west" if mean_x < (GRID_SIZE - 1) / 2 else "east"
        group_of[wid] = (f"cap:{cap}", f"region:{region}")

    groups = sorted({g for m in group_of.values() for g in m})
    spec = QuotaSpec(lower={g: 1 for g in groups})

    exact_ok, opt_cost, _ = exact_min_cost(problem, spec, group_of)
    if not exact_ok or not opt_cost:
        return {"theta": theta, "instance": idx, "feasible": False}

    freq = lp_rounding_frequency(problem, spec, group_of)
    rep = lp_rounding_bounded(problem, spec, group_of, repair=True)
    best = lp_rounding_best(problem, spec, group_of)
    greedy = greedy_bounded_overlap_cover(problem, spec, group_of)

    delta = rep["delta"]
    gamma = freq["gamma"]
    h_delta = sum(1.0 / i for i in range(1, delta + 1))
    lp_cost = freq["lp_cost"] or 0.0
    return {
        "theta": theta, "instance": idx, "feasible": True,
        "n_workers": len(group_of), "n_groups": len(groups),
        "delta": delta, "gamma": gamma, "h_delta": round(h_delta, 4),
        "bidirectional": gamma <= delta,
        "opt_cost": round(opt_cost, 4),
        "lp_cost": lp_cost,
        "lp_over_opt": round(lp_cost / opt_cost, 4) if opt_cost else None,
        "freq_covered": freq["covered"],
        "freq_uncovered": len(freq["uncovered"]),
        "freq_cost": freq["total_cost"],
        "freq_ratio": round(freq["total_cost"] / opt_cost, 4),
        "freq_bound": round(gamma * lp_cost, 4),
        "freq_ok": freq["total_cost"] <= gamma * lp_cost + 1e-6,
        "rep_covered": rep["covered"],
        "rep_cost": rep["total_cost"],
        "rep_ratio": round(rep["total_cost"] / opt_cost, 4),
        "rep_bound": round(2 * delta * lp_cost, 4),
        "rep_ok": rep["total_cost"] <= 2 * delta * lp_cost + 1e-6,
        "best_cost": best["total_cost"],
        "best_ratio": round(best["total_cost"] / opt_cost, 4),
        "best_bound": best["guarantee_value"],
        "best_ok": best["within_guarantee"],
        "best_chosen": best["chosen"],
        "greedy_cost": round(greedy.cost, 4),
        "greedy_ratio": round(greedy.cost / opt_cost, 4),
        "greedy_feasible": greedy.feasible,
        "greedy_within_h": greedy.cost <= h_delta * opt_cost + 1e-6,
        "provenance": "real T-Drive trajectories; synthetic preference scores; "
                      "capability x spatial-half overlapping groups",
    }


def main() -> int:
    rows: List[dict] = []
    for theta in THETAS:
        for idx in range(INSTANCES):
            r = run_one(theta, idx)
            rows.append(r)
            print("theta=%.1f inst=%d feasible=%s Δ=%s Γ=%s bidir=%s "
                  "freq_cov=%s freq_r=%s rep_r=%s greedy_r=%s" % (
                      r["theta"], r["instance"], r.get("feasible"),
                      r.get("delta"), r.get("gamma"), r.get("bidirectional"),
                      r.get("freq_covered"), r.get("freq_ratio"),
                      r.get("rep_ratio"), r.get("greedy_ratio")))
            sys.stdout.flush()

    ok_rows = [r for r in rows if r.get("feasible")]
    summary = {
        "instances": len(rows),
        "feasible_instances": len(ok_rows),
        "delta_values": sorted({r["delta"] for r in ok_rows}),
        "gamma_values": sorted({r["gamma"] for r in ok_rows}),
        "bidirectional_instances": sum(r["bidirectional"] for r in ok_rows),
        "freq_coverage_failures": sum(not r["freq_covered"] for r in ok_rows),
        "freq_bound_violations": sum(not r["freq_ok"] for r in ok_rows),
        "rep_coverage_failures": sum(not r["rep_covered"] for r in ok_rows),
        "rep_bound_violations": sum(not r["rep_ok"] for r in ok_rows),
        "best_bound_violations": sum(not r["best_ok"] for r in ok_rows),
        "greedy_infeasible": sum(not r["greedy_feasible"] for r in ok_rows),
        "greedy_h_violations": sum(not r["greedy_within_h"] for r in ok_rows),
        "freq_ratio_mean": round(mean([r["freq_ratio"] for r in ok_rows]), 4)
        if ok_rows else None,
        "rep_ratio_mean": round(mean([r["rep_ratio"] for r in ok_rows]), 4)
        if ok_rows else None,
        "best_ratio_mean": round(mean([r["best_ratio"] for r in ok_rows]), 4)
        if ok_rows else None,
        "greedy_ratio_mean": round(mean([r["greedy_ratio"] for r in ok_rows]), 4)
        if ok_rows else None,
    }

    payload = {
        "provenance": {
            "kind": "real-data validation of conditional approximation bounds",
            "participants": "real T-Drive trajectories, synthetic preference scores",
            "restriction": "L_g=1, single budget, one route per participant; "
                           "groups = capability tier x spatial half",
            "note": "Checks whether H_Delta / Gamma / 2Delta bounds hold on real "
                    "structural instances. Any violation indicates a bug or a broken "
                    "assumption, not a weaker bound.",
        },
        "config": {"dataset": DATASET, "scale": SCALE, "n_workers": N_WORKERS,
                   "k": K, "thetas": list(THETAS), "instances": INSTANCES},
        "summary": summary,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 真实 T-Drive 重叠分组上的条件性界验证", "",
        "数据：真实 T-Drive 轨迹；偏好分数为合成模型；分组 = capability tier × 空间半区，"
        "每人属于 1 个 capability 组 + 1 个 region 组。", "",
        f"θ ∈ {{{', '.join(str(t) for t in THETAS)}}}，每档 {INSTANCES} 个实例，"
        f"可行实例 {len(ok_rows)}/{len(rows)}。", "",
        "| 项 | 值 |", "|---|---:|",
        f"| Δ 取值 | {summary['delta_values']} |",
        f"| Γ 取值 | {summary['gamma_values']} |",
        f"| 双向有界（Γ≤Δ）实例 | {summary['bidirectional_instances']} |",
        f"| 频率舍入覆盖失败 | {summary['freq_coverage_failures']} |",
        f"| 频率界违反（>Γ·LP*） | {summary['freq_bound_violations']} |",
        f"| 修补覆盖失败 | {summary['rep_coverage_failures']} |",
        f"| 2Δ 界违反 | {summary['rep_bound_violations']} |",
        f"| min(Γ,2Δ) 界违反 | {summary['best_bound_violations']} |",
        f"| 贪心 H_Δ 界违反 | {summary['greedy_h_violations']} |",
        f"| 贪心不可行 | {summary['greedy_infeasible']} |",
        "", "## 经验比值（相对 MILP OPT）", "",
        "| 方法 | 比值均值 |", "|---|---:|",
        f"| 频率舍入 | {summary['freq_ratio_mean']} |",
        f"| 阈值+修补 | {summary['rep_ratio_mean']} |",
        f"| min(Γ,2Δ) 取优 | {summary['best_ratio_mean']} |",
        f"| H_Δ 贪心 | {summary['greedy_ratio_mean']} |",
        "", "## 结论边界", "",
        "* 这是**界是否成立**的校验，不是界紧不紧的证据；比值远低于界是正常现象。",
        "* 组结构为 capability × 空间半区，Δ=2、Γ=该组人数，属特定几何构造，"
        "不能外推到任意重叠结构。",
        "* 偏好分数为合成模型，本实验不能解释为真实用户偏好；只说明算法在真实轨迹"
        "导出的分组结构上满足命题。",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[6:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
