r"""LP 舍入条件性常数近似实验（定理 A/B 验证）。

    py -3.14 A_prime_followup\experiments\run_overlap_lp_rounding.py

受限设定：每组下界 L_g=1、单预算、每人至多一条路线。记
Δ = max_w |groups_of(w)|（集合大小上界），
Γ = max_g |{w : g ∈ groups_of(w)}|（群体度上界）。

* 双向有界（Γ ≤ Δ，定理 A）：阈值 τ=1/Δ 舍入即覆盖全部群体，成本 ≤ Δ·LP*。
* 仅集合大小有界（定理 B）：阈值舍入 + 每个未覆盖群体补最便宜覆盖者，
  成本 ≤ 2Δ·LP*。

本实验分别构造两类实例，用 MILP 精确 OPT 核验：
1. 双向有界：阈值舍入的未覆盖数应恒为 0，total/OPT 应 ≤ Δ；
2. 仅集合大小有界：修补后覆盖数应等于实例数，total/OPT 应 ≤ 2Δ。
同时报告 LP*/OPT 以说明 LP 下界松紧。
"""

from __future__ import annotations

import json
import os
import random
import sys
import types
from statistics import mean
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))

from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from aprime.solvers.overlap_approx import (  # noqa: E402
    exact_min_cost,
    greedy_bounded_overlap_cover,
    lp_rounding_best,
    lp_rounding_bounded,
    lp_rounding_frequency,
)


def _cand(wid: str, cost: int) -> Candidate:
    return Candidate(wid=wid, path=tuple((i, 0, i) for i in range(cost)),
                     cells=frozenset((i, 0) for i in range(cost)), sat=1.0, tag="s")


def _build(group_of, cands):
    cfg = APrimeConfig(theta=0.0, budget=1e9, budget_kind="steps", k_cand=1)
    problem = SelectionProblem(types.SimpleNamespace(budget=1e9), cands, cfg)
    spec = QuotaSpec(lower={g: 1 for g in {x for v in group_of.values() for x in v}})
    return problem, spec


def _bidirectional(rng: random.Random, delta: int, q: int, n: int):
    """构造集合大小 ≤ delta 且群体度 ≤ delta 的实例（定理 A 的设定）。"""
    groups = [f"g{i}" for i in range(q)]
    degree = {g: 0 for g in groups}
    group_of: Dict[str, Tuple[str, ...]] = {}
    cands: List[Candidate] = []
    attempts = 0
    while len(cands) < n and attempts < n * 30:
        attempts += 1
        size = rng.randint(1, delta)
        gs = tuple(sorted(rng.sample(groups, min(size, q))))
        if any(degree[g] >= delta for g in gs):
            continue
        wid = f"w{len(cands):04d}"
        group_of[wid] = gs
        for g in gs:
            degree[g] += 1
        cands.append(_cand(wid, rng.randint(1, 9)))
    # 覆盖性：度为 0 的群体补一个单体集合（度上限仍 ≤ delta ≥ 1）
    for j, g in enumerate(groups):
        if degree[g] == 0:
            wid = f"c{j:04d}"
            group_of[wid] = (g,)
            degree[g] += 1
            cands.append(_cand(wid, rng.randint(1, 9)))
    return group_of, cands


def _set_size_only(rng: random.Random, delta: int, q: int, n: int,
                   add_singletons: bool = True):
    """构造仅有集合大小 ≤ delta 的实例（群体度可超过 delta，定理 B 的设定）。

    ``add_singletons=False`` 时改用多集合成员保证覆盖，使 LP 更容易取分数解，
    从而真正触发定理 B 的修补路径。
    """
    groups = [f"g{i}" for i in range(q)]
    group_of: Dict[str, Tuple[str, ...]] = {}
    cands: List[Candidate] = []
    for i in range(n):
        size = rng.randint(1, delta)
        gs = tuple(sorted(rng.sample(groups, min(size, q))))
        wid = f"w{i:04d}"
        group_of[wid] = gs
        cands.append(_cand(wid, rng.randint(1, 9)))
    for j, g in enumerate(groups):
        wid = f"c{j:04d}"
        if add_singletons or delta < 2:
            group_of[wid] = (g,)
        else:
            group_of[wid] = tuple(sorted({g, groups[(j + 1) % q]}))
        cands.append(_cand(wid, rng.randint(1, 9)))
    return group_of, cands


def run(mode: str, delta: int, q: int, n: int, trials: int, seed: int,
        add_singletons: bool = True) -> dict:
    rng = random.Random(seed)
    builder = _bidirectional if mode == "bidirectional" else _set_size_only
    rows = []
    for t in range(trials):
        if mode == "bidirectional":
            group_of, cands = builder(rng, delta, q, n)
        else:
            group_of, cands = builder(rng, delta, q, n,
                                      add_singletons=add_singletons)
        problem, spec = _build(group_of, cands)
        opt_ok, opt_cost, _ = exact_min_cost(problem, spec, group_of)
        if not opt_ok or not opt_cost:
            continue
        lp = lp_rounding_bounded(problem, spec, group_of, repair=(mode != "bidirectional"))
        greedy = greedy_bounded_overlap_cover(problem, spec, group_of)
        rows.append({
            "trial": t,
            "opt_cost": round(opt_cost, 4),
            "lp_cost": lp["lp_cost"],
            "lp_ratio_to_opt": round(lp["lp_cost"] / opt_cost, 4) if lp["lp_cost"] else None,
            "delta": lp["delta"], "max_degree": lp["max_degree"],
            "bidirectional": lp["bidirectional"],
            "threshold_uncovered": len(lp["threshold_uncovered"]),
            "repaired_added": len(lp["repaired_added"]),
            "covered": lp["covered"],
            "total_cost": lp["total_cost"],
            "lp_round_ratio": round(lp["total_cost"] / opt_cost, 4),
            "guarantee_factor": lp["guarantee_factor"],
            "within_guarantee": lp["within_guarantee"],
            "greedy_ratio": round(greedy.cost / opt_cost, 4),
            "greedy_feasible": greedy.feasible,
        })
    if not rows:
        return {"mode": mode, "delta": delta, "valid": 0, "rows": []}
    ratios = [r["lp_round_ratio"] for r in rows]
    lp_ratios = [r["lp_ratio_to_opt"] for r in rows if r["lp_ratio_to_opt"]]
    greedy_ratios = [r["greedy_ratio"] for r in rows]
    return {
        "mode": mode, "delta": delta, "q": q, "n": n, "trials": trials,
        "valid": len(rows),
        "summary": {
            "threshold_uncovered_instances": sum(r["threshold_uncovered"] > 0 for r in rows),
            "not_covered_after_repair": sum(not r["covered"] for r in rows),
            "guarantee_violations": sum(not r["within_guarantee"] for r in rows),
            "lp_round_ratio_mean": round(mean(ratios), 4),
            "lp_round_ratio_max": round(max(ratios), 4),
            "lp_ratio_mean": round(mean(lp_ratios), 4) if lp_ratios else None,
            "greedy_ratio_mean": round(mean(greedy_ratios), 4),
            "greedy_ratio_max": round(max(greedy_ratios), 4),
            "repaired_instances": sum(r["repaired_added"] > 0 for r in rows),
        },
        "rows": rows,
    }


def run_frequency(delta: int, q: int, n: int, trials: int, seed: int,
                  add_singletons: bool = True) -> dict:
    """频率舍入（Γ 界）与 min(Γ, 2Δ) 组合界的验证。

    构造仅集合大小 ≤ Δ 的实例，群体度 Γ 可超过 Δ。此时旧的“双向有界”条件
    （Γ ≤ Δ）不成立，但频率舍入仍应全覆盖——这正是需要被证伪的点。
    """
    rng = random.Random(seed)
    rows = []
    for t in range(trials):
        group_of, cands = _set_size_only(rng, delta, q, n,
                                         add_singletons=add_singletons)
        problem, spec = _build(group_of, cands)
        opt_ok, opt_cost, _ = exact_min_cost(problem, spec, group_of)
        if not opt_ok or not opt_cost:
            continue
        freq = lp_rounding_frequency(problem, spec, group_of)
        best = lp_rounding_best(problem, spec, group_of)
        rows.append({
            "trial": t,
            "opt_cost": round(opt_cost, 4),
            "lp_cost": freq["lp_cost"],
            "gamma": freq["gamma"], "delta": delta,
            "gamma_gt_delta": freq["gamma"] > (delta if delta else 0),
            "covered": freq["covered"],
            "uncovered": len(freq["uncovered"]),
            "total_cost": freq["total_cost"],
            "freq_ratio": round(freq["total_cost"] / opt_cost, 4)
            if freq["total_cost"] else None,
            "gamma_guarantee_violation": not freq["within_guarantee"],
            "best_bound_factor": best["bound_factor"],
            "best_cost": best["total_cost"],
            "best_ratio": round(best["total_cost"] / opt_cost, 4)
            if best["total_cost"] else None,
            "best_within_guarantee": best["within_guarantee"],
            "best_chosen": best["chosen"],
        })
    if not rows:
        return {"mode": "frequency", "delta": delta, "valid": 0, "rows": []}
    ratios = [r["freq_ratio"] for r in rows if r["freq_ratio"]]
    best_ratios = [r["best_ratio"] for r in rows if r["best_ratio"]]
    return {
        "mode": "frequency", "delta": delta, "q": q, "n": n,
        "trials": trials, "valid": len(rows),
        "summary": {
            "frequency_uncovered_instances": sum(not r["covered"] for r in rows),
            "frequency_guarantee_violations": sum(
                r["gamma_guarantee_violation"] for r in rows),
            "gamma_gt_delta_instances": sum(r["gamma_gt_delta"] for r in rows),
            "freq_ratio_mean": round(mean(ratios), 4) if ratios else None,
            "freq_ratio_max": round(max(ratios), 4) if ratios else None,
            "best_guarantee_violations": sum(
                not r["best_within_guarantee"] for r in rows),
            "best_ratio_mean": round(mean(best_ratios), 4) if best_ratios else None,
            "best_ratio_max": round(max(best_ratios), 4) if best_ratios else None,
            "bound_factor_mean": round(mean([r["best_bound_factor"] for r in rows]), 4),
        },
        "rows": rows,
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--deltas", default="2,3,4,6,8")
    ap.add_argument("--groups", type=int, default=10)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--trials", type=int, default=120)
    ap.add_argument("--seed", type=int, default=4201)
    ap.add_argument("--no-singleton", action="store_true",
                    help="set_size_only 模式下不加单体集合，更易触发定理 B 的修补路径")
    ap.add_argument("--tag", default="", help="结果文件名后缀")
    args = ap.parse_args()
    deltas = [int(x) for x in args.deltas.split(",") if x.strip()]

    results = {}
    for mode in ("bidirectional", "set_size_only"):
        runs = []
        for j, d in enumerate(deltas):
            r = run(mode, d, args.groups, args.n, args.trials, args.seed + j * 6151,
                    add_singletons=not args.no_singleton)
            runs.append(r)
            s = r.get("summary", {})
            print("%-13s delta=%d valid=%d uncovered=%s not_covered=%s "
                  "ratio_mean=%s ratio_max=%s guar_viol=%s repaired=%s" % (
                      mode, d, r.get("valid", 0), s.get("threshold_uncovered_instances"),
                      s.get("not_covered_after_repair"), s.get("lp_round_ratio_mean"),
                      s.get("lp_round_ratio_max"), s.get("guarantee_violations"),
                      s.get("repaired_instances")))
            sys.stdout.flush()
        results[mode] = runs

    freq_runs = []
    for j, d in enumerate(deltas):
        r = run_frequency(d, args.groups, args.n, args.trials,
                          args.seed + j * 7717,
                          add_singletons=not args.no_singleton)
        freq_runs.append(r)
        s = r.get("summary", {})
        print("%-13s delta=%d valid=%d uncovered=%s gamma>delta=%s "
              "freq_ratio_mean=%s gamma_viol=%s best_viol=%s" % (
                  "frequency", d, r.get("valid", 0),
                  s.get("frequency_uncovered_instances"),
                  s.get("gamma_gt_delta_instances"),
                  s.get("freq_ratio_mean"),
                  s.get("frequency_guarantee_violations"),
                  s.get("best_guarantee_violations")))
        sys.stdout.flush()
    results["frequency"] = freq_runs

    payload = {
        "provenance": {
            "kind": "LP rounding conditional constant approximation",
            "participants": "synthetic",
            "restriction": "L_g=1, single budget, one route per participant; "
                           "Delta = max set size; Gamma = max group degree",
            "note": "Theorem A (Gamma<=Delta): threshold rounding cost <= Delta*LP*, covers all. "
                    "Theorem B (set size only): threshold + repair cost <= 2*Delta*LP*. "
                    "Theorem C (frequency, no Gamma<=Delta coupling): tau=1/Gamma covers all, cost <= Gamma*LP*. "
                    "LP* is a lower bound on OPT.",
        },
        "config": {"deltas": deltas, "groups": args.groups, "n": args.n,
                   "trials": args.trials, "seed": args.seed},
        "runs": results,
    }
    out_json = os.path.join(HERE, "..", "results",
                            f"overlap_lp_rounding{('_' + args.tag) if args.tag else ''}.json")
    out_md = os.path.join(HERE, "..", "results",
                          f"overlap_lp_rounding{('_' + args.tag) if args.tag else ''}.md")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# LP 舍入的条件性常数近似（定理 A/B/C 验证）", "",
        "设定：`L_g=1`、单预算、每人至多一条路线。`Δ` = 集合大小上界，`Γ` = 群体度上界。", "",
        "* 定理 A（`Γ ≤ Δ`）：阈值 `τ=1/Δ` 舍入覆盖全部群体，成本 ≤ `Δ·LP*`。",
        "* 定理 B（仅集合大小 ≤ Δ）：阈值舍入 + 每个未覆盖群体补最便宜覆盖者，成本 ≤ `2Δ·LP*`。",
        "* 定理 C（频率舍入，无 `Γ ≤ Δ` 耦合）：`τ=1/Γ` 舍入全覆盖，成本 ≤ `Γ·LP*`。", "",
        "## 双向有界（定理 A）", "",
        "| Δ | 实例 | 阈值未覆盖 | 修补后未覆盖 | 比值均值 | 比值最大 | 保证违反 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results["bidirectional"]:
        s = r.get("summary")
        if not s:
            lines.append("| %d | 0 | — | — | — | — | — |" % r["delta"])
            continue
        lines.append("| %d | %d | %d | %d | %.4f | %.4f | %d |" % (
            r["delta"], r["valid"], s["threshold_uncovered_instances"],
            s["not_covered_after_repair"], s["lp_round_ratio_mean"],
            s["lp_round_ratio_max"], s["guarantee_violations"]))
    lines += ["", "## 仅集合大小有界（定理 B）", "",
              "| Δ | 实例 | 触发修补 | 修补后未覆盖 | 比值均值 | 比值最大 | 保证违反 |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results["set_size_only"]:
        s = r.get("summary")
        if not s:
            lines.append("| %d | 0 | — | — | — | — | — |" % r["delta"])
            continue
        lines.append("| %d | %d | %d | %d | %.4f | %.4f | %d |" % (
            r["delta"], r["valid"], s["repaired_instances"],
            s["not_covered_after_repair"], s["lp_round_ratio_mean"],
            s["lp_round_ratio_max"], s["guarantee_violations"]))
    lines += ["", "## 频率舍入，无 Γ≤Δ 耦合（定理 C）", "",
              "| Δ | 实例 | Γ>Δ 实例数 | 频率未覆盖 | 频率保证违反 | Γ·LP 界比值均值 | 界比值最大 |", 
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results["frequency"]:
        s = r.get("summary")
        if not s:
            lines.append("| %d | 0 | — | — | — | — | — |" % r["delta"])
            continue
        lines.append("| %d | %d | %d | %d | %d | %.4f | %.4f |" % (
            r["delta"], r["valid"], s["gamma_gt_delta_instances"],
            s["frequency_uncovered_instances"],
            s["frequency_guarantee_violations"],
            s["freq_ratio_mean"], s["freq_ratio_max"]))
    lines += [
        "", "## 结论边界", "",
        "* 三个保证都是**条件性**的：需要 `L_g=1`、单预算、每人一条路线；上界与多资源预算不在范围内。",
        "* 定理 A 的覆盖性是证明结论，实验中未覆盖数应为 0；若不为 0 说明实现或假设有误，应视为 bug。",
        "* 定理 C 的关键收益：在 `Γ>Δ`（双向有界条件不成立）的实例中，频率舍入仍能全覆盖；表中 `Γ>Δ 实例数` 为非零即说明该耦合条件并非必要。",
        "* 定理 B 的 `2Δ` 是上界，不是紧界；实测比值通常远小于该上界，因此**不能用实测均值宣称更优界**。",
        "* `LP*/OPT ≤ 1` 是放松问题的直接后果，仅用于说明下界松紧。",
    ]
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", out_json)
    print("wrote", out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
