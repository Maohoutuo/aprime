r"""端到端评估：重叠分组下贪心 vs LP 舍入在固定预算下的表现。

    py -3.14 A_prime_followup\experiments\run_overlap_endtoend.py

背景：命题给出贪心的 (1+ln Q) 对数界与 LP 舍入的条件性常数界（Γ、2Δ），
但这些都是“相对 LP*/OPT 的成本界”，**不直接等价于固定预算下的可行性**。
本实验在同一组重叠分组实例上，把预算设为 exact OPT，比较：

1. 边际增益贪心 (greedy_overlap_cover)
2. 频率舍入 (lp_rounding_frequency, τ=1/Γ，无耦合条件)
3. 阈值舍入 + 有界修补 (lp_rounding_bounded, τ=1/Δ，≤2Δ·LP*)
4. min(Γ,2Δ) 取优 (lp_rounding_best)

核心指标：预算=OPT 时的**假阴性率**（OPT ≤ budget < method cost，即算法把可行实例判为不可行）、
成本/OPT 比值、完整覆盖率。

设计：
* 合成实例：重叠成员、单位/多样成本、L_g=1，每人至多一条最便宜路线；
* 真实实例：T-Drive capability × 空间半区重叠（与 run_overlap_bound_real.py 同构造）。

不在其中做新的理论主张：量化“贪心假阴性”与“LP 舍入假阴性”的差距，作为端到端证据。
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from statistics import mean
from typing import Dict, List, Optional, Tuple

import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))

from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from aprime.solvers.overlap_approx import (  # noqa: E402
    exact_min_cost,
    greedy_overlap_cover,
    lp_rounding_best,
    lp_rounding_bounded,
    lp_rounding_frequency,
)

OUT_JSON = os.path.join(HERE, "..", "results", "overlap_endtoend.json")
OUT_MD = os.path.join(HERE, "..", "results", "overlap_endtoend.md")


def _cand(wid: str, cost: int) -> Candidate:
    return Candidate(wid=wid, path=tuple((i, 0, i) for i in range(cost)),
                     cells=frozenset((i, 0) for i in range(cost)), sat=1.0, tag="s")


def _synthetic_instance(rng: random.Random, n: int, g: int, p: float,
                        cost_spread: int = 12):
    labels = tuple(f"g{i}" for i in range(g))
    group_of: Dict[str, Tuple[str, ...]] = {}
    cands: List[Candidate] = []
    for i in range(n):
        wid = f"w{i:03d}"
        gs = tuple(labels[j] for j in range(g) if rng.random() < p)
        if not gs:
            gs = (rng.choice(labels),)
        group_of[wid] = gs
        # 每人最多保留一条最便宜路线（与 LP 舍入/贪心的弱支配假设一致）
        cost = rng.randint(1, cost_spread)
        cands.append(_cand(wid, cost))
    lower = {label: 1 for label in labels}
    cfg = APrimeConfig(theta=0.0, budget=float(n * 20),
                       budget_kind="steps", k_cand=1)
    problem = SelectionProblem(types.SimpleNamespace(budget=float(n * 20)), cands, cfg)
    return problem, QuotaSpec(lower=lower), group_of


def _real_instance(theta: float, idx: int):
    """T-Drive capability × 空间半区重叠（与 run_overlap_bound_real.py 同构造）。"""
    from aprime.candidates import build_candidates  # noqa: E402
    from aprime.dense import make_dense_instance  # noqa: E402
    from aprime.groups import capability_groups  # noqa: E402
    from aprime.model import make_problem  # noqa: E402

    inst = make_dense_instance(dataset="tdrive", scale="small", n_workers=60,
                               source="tdrive", index=idx)
    cands = build_candidates(inst, k=12, seed=5000 + idx)
    problem = make_problem(inst, cands,
                           APrimeConfig(theta=theta, k_cand=12,
                                        budget=1e9, budget_kind="steps"))
    capability = capability_groups(problem, scheme="value")
    by_worker: Dict[str, list] = {}
    for c in problem.eligible:
        by_worker.setdefault(c.wid, []).append(c)
    group_of: Dict[str, Tuple[str, ...]] = {}
    for wid, routes in by_worker.items():
        cap = capability.get(wid)
        if cap is None:
            continue
        xs = [x for c in routes for x, _ in c.cells]
        mean_x = sum(xs) / len(xs) if xs else 15.5
        region = "west" if mean_x < 15.5 else "east"
        group_of[wid] = (f"cap:{cap}", f"region:{region}")
    groups = sorted({g for m in group_of.values() for g in m})
    spec = QuotaSpec(lower={g: 1 for g in groups})
    return problem, spec, group_of


def _evaluate_one(problem: SelectionProblem, spec: QuotaSpec,
                  group_of: Dict[str, Tuple[str, ...]]) -> dict:
    """对单实例跑四种方法，返回指标。"""
    t0 = time.perf_counter()
    opt_ok, opt_cost, _ = exact_min_cost(problem, spec, group_of)
    t_opt = time.perf_counter() - t0

    row = {
        "opt_ok": opt_ok, "opt_cost": round(opt_cost, 4) if opt_cost else None,
        "opt_time_s": round(t_opt, 6),
    }
    if not opt_ok or not opt_cost:
        row.update({"reason": "infeasible"})
        return row

    budget = float(opt_cost)
    problem.cfg.budget = budget

    # 1) greedy
    t0 = time.perf_counter()
    greedy = greedy_overlap_cover(problem, spec, group_of)
    t_g = time.perf_counter() - t0
    greedy_ok = greedy.cost <= budget + 1e-9 and not greedy.deficits
    row.update({
        "greedy_cost": round(greedy.cost, 4),
        "greedy_ratio": round(greedy.cost / opt_cost, 4),
        "greedy_feasible_at_opt": greedy_ok,
        "greedy_deficits": dict(greedy.deficits),
        "greedy_time_s": round(t_g, 6),
    })

    # 2) frequency (Γ bound, no coupling)
    t0 = time.perf_counter()
    freq = lp_rounding_frequency(problem, spec, group_of)
    t_f = time.perf_counter() - t0
    freq_ok = freq["covered"] and freq["total_cost"] <= budget + 1e-9
    row.update({
        "freq_gamma": freq["gamma"],
        "freq_cost": freq["total_cost"],
        "freq_ratio": round(freq["total_cost"] / opt_cost, 4),
        "freq_covered": freq["covered"],
        "freq_feasible_at_opt": freq_ok,
        "freq_bound": round(freq["gamma"] * freq["lp_cost"], 4),
        "freq_within_bound": freq["within_guarantee"],
        "freq_time_s": round(t_f, 6),
    })

    # 3) bounded repair (2Δ bound)
    t0 = time.perf_counter()
    rep = lp_rounding_bounded(problem, spec, group_of, repair=True)
    t_r = time.perf_counter() - t0
    rep_ok = rep["covered"] and rep["total_cost"] <= budget + 1e-9
    row.update({
        "rep_delta": rep["delta"],
        "rep_cost": rep["total_cost"],
        "rep_ratio": round(rep["total_cost"] / opt_cost, 4),
        "rep_covered": rep["covered"],
        "rep_feasible_at_opt": rep_ok,
        "rep_bound": round(2 * rep["delta"] * rep["lp_cost"], 4),
        "rep_within_bound": rep["within_guarantee"],
        "rep_time_s": round(t_r, 6),
    })

    # 4) best of frequency / repair
    best = lp_rounding_best(problem, spec, group_of)
    best_ok = best["covered"] and best["total_cost"] <= budget + 1e-9
    row.update({
        "best_chosen": best["chosen"],
        "best_cost": best["total_cost"],
        "best_ratio": round(best["total_cost"] / opt_cost, 4),
        "best_feasible_at_opt": best_ok,
        "best_bound_factor": best["bound_factor"],
        "best_within_bound": best["within_guarantee"],
    })
    return row


def run_synthetic(seed: int, instances: int, n: int, g: int, p: float) -> dict:
    rng = random.Random(seed)
    rows: List[dict] = []
    for i in range(instances):
        problem, spec, group_of = _synthetic_instance(rng, n, g, p)
        r = _evaluate_one(problem, spec, group_of)
        r.update({"kind": "synthetic", "seed": seed, "instance": i,
                  "n": n, "groups": g, "overlap_prob": p})
        rows.append(r)
    return _summarize(rows)


def run_real(thetas: Tuple[float, ...], instances: int) -> dict:
    rows: List[dict] = []
    for theta in thetas:
        for idx in range(instances):
            problem, spec, group_of = _real_instance(theta, idx)
            r = _evaluate_one(problem, spec, group_of)
            r.update({"kind": "real", "theta": theta, "instance": idx,
                      "n": len(group_of), "groups": len(spec.groups)})
            rows.append(r)
    return _summarize(rows)


def _summarize(rows: List[dict]) -> dict:
    feas = [r for r in rows if r.get("opt_ok") and "opt_cost" in r]
    def rate(key):
        vals = [r for r in feas if r.get(key) is not None]
        if not vals:
            return None
        return round(sum(1 for r in vals if not r[key]) / len(vals), 4)
    def mean_ratio(key):
        vals = [r[key] for r in feas if r.get(key) is not None]
        return round(mean(vals), 4) if vals else None
    return {
        "instances": len(rows), "exact_feasible": len(feas),
        "greedy_fn_rate": rate("greedy_feasible_at_opt"),
        "freq_fn_rate": rate("freq_feasible_at_opt"),
        "rep_fn_rate": rate("rep_feasible_at_opt"),
        "best_fn_rate": rate("best_feasible_at_opt"),
        "greedy_ratio_mean": mean_ratio("greedy_ratio"),
        "freq_ratio_mean": mean_ratio("freq_ratio"),
        "rep_ratio_mean": mean_ratio("rep_ratio"),
        "best_ratio_mean": mean_ratio("best_ratio"),
        "rows": rows,
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7701)
    ap.add_argument("--instances", type=int, default=300)
    ap.add_argument("--n", type=int, default=14)
    ap.add_argument("--groups", type=int, default=5)
    ap.add_argument("--overlap-prob", type=float, default=0.5)
    ap.add_argument("--real-thetas", default="0.3,0.6,0.9")
    ap.add_argument("--real-instances", type=int, default=5)
    args = ap.parse_args()
    thetas = tuple(float(x) for x in args.real_thetas.split(",") if x.strip())

    synth = run_synthetic(args.seed, args.instances, args.n, args.groups,
                          args.overlap_prob)
    real = run_real(thetas, args.real_instances)

    payload = {
        "provenance": {
            "kind": "end-to-end fixed-budget comparison: greedy vs LP rounding",
            "restriction": "L_g=1, single budget, one cheapest route per participant",
            "note": "Budget set to exact MILP OPT per instance. False negative = OPT <= "
                    "budget < method cost (algorithm calls a feasible instance infeasible). "
                    "Not a new theoretical claim; empirical gap quantification only.",
        },
        "config": {"seed": args.seed, "instances": args.instances, "n": args.n,
                   "groups": args.groups, "overlap_prob": args.overlap_prob,
                   "real_thetas": list(thetas), "real_instances": args.real_instances},
        "synthetic": synth,
        "real": real,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 端到端固定预算评估：贪心 vs LP 舍入", "",
        "设定：每实例预算设为 exact MILP OPT；L_g=1、单预算、每人一条最便宜路线。",
        "假阴性 = OPT ≤ budget < method 成本（算法把可行实例判为不可行）。", "",
        "## 合成实例", "",
        "| 指标 | 贪心 | 频率舍入(Γ) | 修补(2Δ) | min(Γ,2Δ) |",
        "|---|---:|---:|---:|---:|",
        f"| 假阴性率 | {synth['greedy_fn_rate']} | {synth['freq_fn_rate']} | "
        f"{synth['rep_fn_rate']} | {synth['best_fn_rate']} |",
        f"| 成本/OPT 均值 | {synth['greedy_ratio_mean']} | {synth['freq_ratio_mean']} | "
        f"{synth['rep_ratio_mean']} | {synth['best_ratio_mean']} |",
        "", "## 真实 T-Drive 实例", "",
        "| 指标 | 贪心 | 频率舍入(Γ) | 修补(2Δ) | min(Γ,2Δ) |",
        "|---|---:|---:|---:|---:|",
        f"| 假阴性率 | {real['greedy_fn_rate']} | {real['freq_fn_rate']} | "
        f"{real['rep_fn_rate']} | {real['best_fn_rate']} |",
        f"| 成本/OPT 均值 | {real['greedy_ratio_mean']} | {real['freq_ratio_mean']} | "
        f"{real['rep_ratio_mean']} | {real['best_ratio_mean']} |",
        "", "## 结论边界", "",
        "* 这是经验差距量化，不是新的理论界；LP 舍入的常数界相对 LP*，不直接等价于固定预算可行性。",
        "* 合成实例用 p=0.5 等中等重叠，区分度高于真实实例（真实实例多已达 OPT，比值 1.0）。",
        "* 若 LP 舍入假阴性率显著低于贪心，说明在预算紧张时 LP 舍入更适合做可行性诊断的后端。",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
