r"""Pareto 主图上加入 LP 舍入种子策略（真实 T-Drive）。

    py -3.14 A_prime_followup\experiments\run_pareto_lp.py --n 8 --theta 0,0.45,0.9

在 run_pareto_quota.py 的同一实例 / θ / tier / κ 格子上，额外加入：

* **LP_seed**：先按**重叠分组**（capability tier × 空间半区，每人 2 组）跑
  LP 舍入 $\min(\Gamma,2\Delta)$，保证每个重叠组至少 1 人；再用剩余预算做纯覆盖
  贪心填充。弱下界是 $L_g=1$，与 GQC/QG 的硬比例下界**不是同一约束**。

其余三种方法（A′/GQC/QG）沿用 run_pareto_quota.py 的实现，便于同图对比。
报告覆盖率、``gqc_gap``（按 capability **划分**算，与基线可比）、弱下界满足率、
capability 空组数，以及各方法的可行率与耗时。

口径提醒：LP_seed 的弱下界比 GQC/QG 的 κ·份额 宽松，因此它在 Pareto 图上天然
偏「低偏差 / 高覆盖」端，这不代表它在同一约束下更优——这正是需要可视化的点。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))  # aprime package
sys.path.insert(0, _HERE)  # sibling experiments modules

import aprime  # noqa: F401,E402
from aprime import groups as G  # noqa: E402
from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.availability import require_available  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.quota import QuotaSpec, eligible_cost_map  # noqa: E402
from aprime.solvers import gqc as GQC  # noqa: E402
from aprime.solvers.greedy import solve  # noqa: E402
from aprime.solvers.overlap_approx import (  # noqa: E402
    exact_min_cost,
    lp_rounding_best,
)
from mapus.data.instances import make_mapus_instance  # noqa: E402

GRID_SIZE = 32


def _unit(problem, c) -> float:
    return 1.0 if problem.cfg.budget_kind == "count" else float(c.steps)


def _overlap_groups(problem) -> Tuple[Dict[str, Tuple[str, ...]], Dict[str, str]]:
    cap = G.capability_groups(problem, scheme="value")
    by_worker: Dict[str, list] = {}
    for c in problem.eligible:
        by_worker.setdefault(c.wid, []).append(c)
    overlap: Dict[str, Tuple[str, ...]] = {}
    partition: Dict[str, str] = {}
    for wid, routes in by_worker.items():
        g = cap.get(wid)
        if g is None:
            continue
        partition[wid] = g
        xs = [x for c in routes for x, _ in c.cells]
        mean_x = sum(xs) / len(xs) if xs else (GRID_SIZE - 1) / 2
        region = "west" if mean_x < (GRID_SIZE - 1) / 2 else "east"
        overlap[wid] = (g, f"region:{region}")
    return overlap, partition


def _weak_ok(sel, overlap: Dict[str, Tuple[str, ...]]) -> bool:
    chosen = {c.wid for c in sel}
    groups = {g for v in overlap.values() for g in v}
    hit = {g for w in chosen for g in overlap.get(w, ())}
    return groups <= hit


def _empty_cap_groups(sel, partition: Dict[str, str]) -> int:
    chosen = {c.wid for c in sel}
    all_groups = set(partition.values())
    hit = {partition[w] for w in chosen if w in partition}
    return len(all_groups - hit)


def _lp_seed_arm(problem, overlap, partition):
    """LP 舍入种子 + 剩余预算贪心填充。返回 (sel, weak_ok)。"""
    groups = sorted({g for v in overlap.values() for g in v})
    spec = QuotaSpec(lower={g: 1 for g in groups})
    best = lp_rounding_best(problem, spec, overlap)
    if not best["covered"] or not best["chosen"]:
        # LP 无法覆盖弱下界（理论上不应发生，因为 L_g=1 且组非空）
        return [], False
    detail = best["frequency"] if best["chosen"] == "frequency" else best["repair"]
    picked = detail.get("picked", [])
    cheapest = {}
    for w in problem.eligible_workers():
        opts = [c for c in problem.by_worker[w] if problem.is_eligible(c)]
        if opts:
            cheapest[w] = min(opts, key=lambda c: (_unit(problem, c), c.steps, c.tag))
    sel = [cheapest[w] for w in picked if w in cheapest]
    cost = sum(_unit(problem, c) for c in sel)
    budget = float(problem.budget)
    if cost > budget + 1e-9:
        return [], False
    used = {c.wid for c in sel}
    covered = set()
    for c in sel:
        covered |= c.cells
    for e in sorted(problem.eligible, key=lambda c: -len(c.cells - covered)):
        if e.wid in used:
            continue
        u = _unit(problem, e)
        if cost + u > budget + 1e-9:
            continue
        gain = len(e.cells - covered)
        if gain <= 0:
            continue
        sel.append(e)
        used.add(e.wid)
        cost += u
        covered |= e.cells
    return sel, _weak_ok(sel, overlap)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="tdrive_small")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--target-k", type=int, default=12)
    ap.add_argument("--theta", default="0,0.45,0.9")
    ap.add_argument("--kappas", default="0.5,0.75,1.0")
    ap.add_argument("--tiers", default="1.0,1.5")
    ap.add_argument("--source", default="tdrive")
    ap.add_argument("--urban", choices=["osm", "synthetic"], default="osm")
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()
    require_available("E1.1")
    thetas = [float(x) for x in args.theta.split(",") if x.strip()]
    kappas = [float(x) for x in args.kappas.split(",") if x.strip()]
    tiers = [float(x) for x in args.tiers.split(",") if x.strip()]

    from run_pareto_quota import quota_greedy, hard_floors, need_cost

    rows: List[dict] = []
    for i in range(args.n):
        inst = make_mapus_instance(args.setting, i, source=args.source,
                                   urban_source=args.urban)
        cands = build_candidates(inst, k=args.k, seed=211 + i)
        for theta in thetas:
            base = make_problem(inst, cands,
                                APrimeConfig(theta=theta, k_cand=args.k,
                                             budget=1e12, budget_kind="steps"))
            partition = G.capability_groups(base, scheme="value")
            floors_full = hard_floors(base, partition, args.target_k, 1.0)
            need = need_cost(base, partition, floors_full)
            default_budget = make_problem(
                inst, cands, APrimeConfig(theta=theta, k_cand=args.k)).budget
            for tier in tiers:
                budget = need * tier if need > 0 else default_budget
                prob = make_problem(inst, cands,
                                    APrimeConfig(theta=theta, k_cand=args.k,
                                                 budget=budget, budget_kind="steps"))
                overlap, partition2 = _overlap_groups(prob)
                if not overlap:
                    continue
                for kappa in kappas:
                    floors = hard_floors(prob, partition2, args.target_k, kappa)
                    spec = QuotaSpec(lower=floors)
                    try:
                        diag = D.diagnose(prob, spec, partition2, explain=False)
                        spec_feasible = diag.feasible
                    except Exception:
                        spec_feasible = None
                    # A′
                    sels = {}
                    t0 = time.perf_counter()
                    sel_a, _ = solve(prob, with_ls=False)
                    sels["A_prime"] = (sel_a, time.perf_counter() - t0)
                    # GQC
                    t0 = time.perf_counter()
                    params = GQC.GQCParams(kappa=kappa, target_k=args.target_k,
                                           min_rep=0)
                    sel_g, info_g = GQC.gqc_greedy(prob, params)
                    sels["GQC"] = (sel_g, time.perf_counter() - t0)
                    # QG（硬下界；不可行则按最小下界削减）
                    t0 = time.perf_counter()
                    spec_used = spec
                    if spec_feasible is False:
                        rel = D.minimum_relaxation(prob, spec, partition2)
                        red = (rel.get("quota") or {}).get("reduction_by_group") or {}
                        if red:
                            spec_used = QuotaSpec(
                                lower={g: max(0, spec.lower_of(g) - int(red.get(g, 0)))
                                       for g in spec.groups})
                    sel_q, info_q = quota_greedy(prob, spec_used, partition2,
                                                 max_k=args.target_k)
                    sels["QG"] = (sel_q, time.perf_counter() - t0)
                    # LP_seed
                    t0 = time.perf_counter()
                    sel_lp, lp_weak = _lp_seed_arm(prob, overlap, partition2)
                    sels["LP_seed"] = (sel_lp, time.perf_counter() - t0)

                    rec = {"instance": i, "theta": theta, "kappa": kappa,
                           "tier": tier, "budget": round(budget, 3),
                           "need": round(need, 3), "spec_feasible": spec_feasible,
                           "n_eligible": len(prob.eligible), "methods": {}}
                    for name, (sel, secs) in sels.items():
                        rec["methods"][name] = {
                            "coverage": round(prob.coverage(sel), 4),
                            "gap": round(G.gqc_gap(sel, partition2), 4),
                            "n_selected": len(sel),
                            "cost": round(sum(_unit(prob, c) for c in sel), 4),
                            "seconds": round(secs, 4),
                            "weak_ok": _weak_ok(sel, overlap) if name != "LP_seed" else lp_weak,
                            "empty_cap_groups": _empty_cap_groups(sel, partition2),
                        }
                    rows.append(rec)

    # ---------------- 汇总 ----------------
    names = ("A_prime", "GQC", "QG", "LP_seed")
    summary = []
    for theta in thetas:
        for kappa in kappas:
            part = [r for r in rows if r["theta"] == theta and r["kappa"] == kappa]
            if not part:
                continue
            s = {"theta": theta, "kappa": kappa, "n": len(part),
                 "feasible_rate": sum(bool(r["spec_feasible"]) for r in part) / len(part)}
            for name in names:
                s[f"coverage_{name}"] = round(
                    sum(r["methods"][name]["coverage"] for r in part) / len(part), 4)
                s[f"gap_{name}"] = round(
                    sum(r["methods"][name]["gap"] for r in part) / len(part), 4)
                s[f"weak_ok_{name}"] = round(
                    sum(1 for r in part if r["methods"][name]["weak_ok"]) / len(part), 4)
                s[f"empty_{name}"] = round(
                    sum(r["methods"][name]["empty_cap_groups"] for r in part) / len(part), 4)
            summary.append(s)

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, "pareto_lp_seed_tdrive")
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"rows": rows, "summary": summary}, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 真实 T-Drive：Pareto 主图 + LP 舍入种子（P2 扩展）", "",
        f"实例 {args.n}，θ∈{thetas}，κ∈{kappas}，预算档位 {tiers}（相对满足 κ=1 下界的最低成本）。", "",
        "方法：**A′**（无配额）、**GQC**（软比例配额）、**QG**（硬比例下界）、"
        "**LP_seed**（重叠弱下界 LP 舍入 + 贪心填充）。", "",
        "| θ | κ | 配额可行率 | 覆盖 A′ | 覆盖 GQC | 覆盖 QG | 覆盖 LP | 偏差 A′ | 偏差 GQC | 偏差 QG | 偏差 LP | 弱下界 LP | 空组 LP |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        lines.append(
            f"| {s['theta']:.2f} | {s['kappa']:.2f} | {s['feasible_rate']:.2f} | "
            f"{s['coverage_A_prime']:.2f} | {s['coverage_GQC']:.2f} | "
            f"{s['coverage_QG']:.2f} | {s['coverage_LP_seed']:.2f} | "
            f"{s['gap_A_prime']:.3f} | {s['gap_GQC']:.3f} | {s['gap_QG']:.3f} | "
            f"{s['gap_LP_seed']:.3f} | {s['weak_ok_LP_seed']:.2f} | "
            f"{s['empty_LP_seed']:.2f} |")
    lines += [
        "", "## 读法与口径", "",
        "* LP_seed 的弱下界是**重叠组每组 ≥1 人**，比 GQC/QG 的 κ·人数份额宽松得多；"
        "因此它在 Pareto 图上落在「低偏差 + 高覆盖」端是口径差异，不能直接说它更优。",
        "* 偏差（`gqc_gap`）统一按 capability **划分**计算，四种方法可比；"
        "弱下界满足率则只看重叠组是否都有人。",
        "* 真实 T-Drive 轨迹 + 合成偏好；不能解释为真实用户偏好调查。",
    ]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(thetas), figsize=(4.2 * len(thetas), 3.6),
                                 squeeze=False)
        colors = {"A_prime": "tab:gray", "GQC": "tab:blue", "QG": "tab:orange",
                  "LP_seed": "tab:green"}
        labels = {"A_prime": "A′", "GQC": "GQC", "QG": "QG", "LP_seed": "LP_seed"}
        markers = {"A_prime": "o", "GQC": "s", "QG": "^", "LP_seed": "D"}
        for ax, theta in zip(axes[0], thetas):
            part = [r for r in rows if r["theta"] == theta]
            for key in names:
                ax.scatter([r["methods"][key]["gap"] for r in part],
                           [r["methods"][key]["coverage"] for r in part],
                           s=16, alpha=0.65, label=labels[key], c=colors[key],
                           marker=markers[key])
            ax.set_title(f"θ={theta:.2f}")
            ax.set_xlabel("quota gap (L1, capability partition)")
            ax.set_ylabel("coverage")
        handles, labels_ = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels_, loc="lower center", ncol=4)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        png = stem + ".png"
        fig.savefig(png, dpi=160)
        plt.close(fig)
        print("wrote", png)
    except Exception as exc:  # noqa: BLE001
        print("plot skipped:", exc)

    print("wrote", stem + ".json")
    print("wrote", stem + ".md")
    print(json.dumps(summary, ensure_ascii=False)[:800])


if __name__ == "__main__":
    main()
