# -*- coding: utf-8 -*-
"""E-BASE：方法基线对照（研究路线 §7-C 的 P108/P109）+ 统计口径（§7-H）。

    py -3.14 experiments\run_baselines.py --n 30 --theta 0,0.3,0.6

对照方法（同一实例、同一 θ、同一预算、同一候选池）：

* **A′**：边际密度贪心 + 局部搜索（主方法，cap-budget=steps）；
* **greedy_noLS**：A′ 去掉局部搜索（P109 的"不带局部搜索的贪心"）；
* **coverage_greedy**：纯边际覆盖贪心（不做步数归一，P109 的"普通覆盖贪心"）；
* **cost_greedy**：成本优先贪心（优先选最便宜、且能带来覆盖的合法路线）；
* **random**：随机可行解多次取最好；
* **iterative**：随机首元素 + 贪心补齐，多次重启；
* **SA**：模拟退火；
* **GQC**：比例配额软约束（人数份额，κ=1）；
* **exact**：MILP 最优（仅在合法元素数 ≤ 阈值时计算）。

统计：每个方法报均值/标准差/中位数/95% CI（自助法），并做**与 A′ 的配对 Wilcoxon**
检验 + Cohen's d_z + Cliff's delta，最后用 Holm 校正控制多重比较（§7-H）。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))

import aprime  # noqa: F401,E402
from aprime import groups as G  # noqa: E402
from aprime.analysis import stats as S  # noqa: E402
from aprime.analysis.fairness import fairness_report  # noqa: E402
from aprime.availability import require_available  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.provenance import stamp  # noqa: E402
from aprime.solvers import gqc as GQC  # noqa: E402
from aprime.solvers.baselines import (iterative_greedy, random_feasible,  # noqa: E402
                                      sa_greedy)
from aprime.solvers.exact import exact  # noqa: E402
from aprime.solvers.greedy import greedy, solve  # noqa: E402
from mapus.data.instances import make_mapus_instance  # noqa: E402


def cost_greedy(problem):
    """成本优先贪心：每轮在"能带来覆盖"的合法路线里选单位成本最低者。

    这是 P109 要求的"成本贪心"基线——它衡量「省预算」而非「省覆盖」，
    与覆盖贪心构成一对相反的启发式。
    """
    kind = problem.cfg.budget_kind
    elems = list(problem.eligible)
    used, sel, covered, cost = set(), [], set(), 0.0
    while True:
        best, best_key = None, None
        for e in elems:
            if e.wid in used:
                continue
            unit = 1.0 if kind == "count" else float(e.steps)
            if cost + unit > problem.budget + 1e-9:
                continue
            gain = len(e.cells - covered)
            if gain <= 0:
                continue
            key = (unit, -gain)          # 先最便宜，再增益大
            if best is None or key < best_key:
                best, best_key = e, key
        if best is None:
            break
        sel.append(best)
        used.add(best.wid)
        covered |= best.cells
        cost += 1.0 if kind == "count" else float(best.steps)
    return sel, {"solver": "cost_greedy"}


def run_cell(prob, rng, sa_iters, exact_max):
    """对一个格子跑全部方法，返回 {method: (sel, seconds)}。"""
    out: Dict[str, tuple] = {}
    t = time.perf_counter()
    out["A_prime"] = (solve(prob, with_ls=True)[0], time.perf_counter() - t)
    t = time.perf_counter()
    out["greedy_noLS"] = (solve(prob, with_ls=False)[0], time.perf_counter() - t)
    t = time.perf_counter()
    out["coverage_greedy"] = (greedy(prob, ratio=False)[0], time.perf_counter() - t)
    t = time.perf_counter()
    out["cost_greedy"] = (cost_greedy(prob)[0], time.perf_counter() - t)
    t = time.perf_counter()
    out["random"] = (random_feasible(prob, rng, trials=100)[0], time.perf_counter() - t)
    t = time.perf_counter()
    out["iterative"] = (iterative_greedy(prob, rng, restarts=6)[0], time.perf_counter() - t)
    t = time.perf_counter()
    out["SA"] = (sa_greedy(prob, rng, iters=sa_iters)[0], time.perf_counter() - t)
    t = time.perf_counter()
    sel_g, info_g = GQC.gqc_greedy(prob, GQC.GQCParams(kappa=1.0, target_k=12))
    out["GQC"] = (sel_g, time.perf_counter() - t)
    out["_gqc_info"] = (info_g, 0.0)
    if len(prob.eligible) <= exact_max:
        t = time.perf_counter()
        out["exact"] = (exact(prob, time_limit=20.0)[0], time.perf_counter() - t)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="tdrive_small")
    ap.add_argument("--n", type=int, default=30, help="随机实例数（§7-H 要求 ≥30）")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--theta", default="0,0.3,0.6")
    ap.add_argument("--source", default="tdrive")
    ap.add_argument("--urban", choices=["osm", "synthetic"], default="osm")
    ap.add_argument("--sa-iters", type=int, default=1500)
    ap.add_argument("--exact-max-elements", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()
    require_available("E1.1")
    thetas = [float(x) for x in args.theta.split(",") if x.strip()]
    rng = random.Random(args.seed)

    METHODS = ("A_prime", "greedy_noLS", "coverage_greedy", "cost_greedy",
               "random", "iterative", "SA", "GQC", "exact")
    rows: List[dict] = []
    for i in range(args.n):
        inst = make_mapus_instance(args.setting, i, source=args.source,
                                   urban_source=args.urban)
        cands = build_candidates(inst, k=args.k, seed=args.seed + i)
        for theta in thetas:
            prob = make_problem(inst, cands,
                                APrimeConfig(theta=theta, k_cand=args.k))
            group_of = G.capability_groups(prob, scheme="value")
            res = run_cell(prob, rng, args.sa_iters, args.exact_max_elements)
            rec = {"instance": i, "theta": theta, "n_eligible": len(prob.eligible),
                   "n_eligible_workers": len(prob.eligible_workers()),
                   "budget": round(prob.budget, 3), "methods": {}}
            for m in METHODS:
                if m not in res:
                    continue
                sel, secs = res[m]
                rep = fairness_report(prob, sel, grid=(inst.nx, inst.ny),
                                      covered_cells=prob.covered(sel))
                rec["methods"][m] = {
                    "coverage": prob.coverage(sel),
                    "seconds": round(secs, 4),
                    "gqc_gap": round(G.gqc_gap(sel, group_of), 4),
                    "exclusion_gap": rep["exclusion_gap"],
                    "jain_feasible": rep["jain_feasible"],
                    "feasible": prob.feasible(sel),
                    "theta_violations": rep["theta_violations"],
                }
            rec["gqc_floor_ok"] = bool(res["_gqc_info"][0].get("floor_ok"))
            rec["provenance"] = stamp({}, instance=inst).get("provenance")
            rows.append(rec)
        print(f"[inst {i+1}/{args.n}] eligible={rec['n_eligible']} "
              f"cov A′={rec['methods']['A_prime']['coverage']} "
              f"exact={rec['methods'].get('exact', {}).get('coverage', 'n/a')}", flush=True)

    # ---------------- 汇总 + 配对检验 ----------------
    def series(method, field):
        return [r["methods"][method][field] if method in r["methods"] else None
                for r in rows]

    summary = {}
    for m in METHODS:
        if not any(m in r["methods"] for r in rows):
            continue
        cov = series(m, "coverage")
        summary[m] = {
            "coverage": S.describe(cov),
            "seconds": S.describe(series(m, "seconds")),
        }
        if m != "A_prime":
            summary[m]["vs_A_prime"] = S.paired_test(cov, series("A_prime", "coverage"))

    # 多重比较校正（对"方法 vs A′ 的覆盖差"的 p 值）
    pvals = {m: summary[m]["vs_A_prime"]["p_value"]
             for m in summary if "vs_A_prime" in summary[m]
             and "p_value" in summary[m]["vs_A_prime"]}
    correction = S.holm_correction(pvals) if pvals else {}

    # 比值（相对 exact，仅当该格有 exact）
    ratios = {}
    both = [(r["methods"]["A_prime"]["coverage"], r["methods"]["exact"]["coverage"])
            for r in rows if "exact" in r["methods"] and r["methods"]["exact"]["coverage"]]
    if both:
        rs = [a / b for a, b in both]
        ratios["A_prime_over_exact"] = S.describe(rs)
    for m in METHODS:
        pairs = [(r["methods"][m]["coverage"], r["methods"]["exact"]["coverage"])
                 for r in rows if m in r["methods"] and "exact" in r["methods"]
                 and r["methods"]["exact"]["coverage"]]
        if m != "A_prime" and pairs:
            ratios[f"{m}_over_exact"] = S.describe([a / b for a, b in pairs])

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, "baselines_compare")
    payload = {"setting": args.setting, "n": args.n, "k": args.k, "thetas": thetas,
               "seed": args.seed, "summary": summary, "ratios": ratios,
               "holm": correction, "rows": rows}
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 方法基线对照（研究路线 §7-C P108/P109 + §7-H 统计口径）", "",
        f"实例 {args.n}，θ∈{thetas}，k={args.k}，数据 `{args.setting}`（source={args.source}）。",
        "", "配对单位 = (实例, θ) 格子。", "",
        "## 覆盖率（均值 / 标准差 / 中位数 / 95% CI）", "",
        "| 方法 | n | 均值 | 标准差 | 中位数 | 95% CI | 相对 exact 比均值 | 均值耗时(s) |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for m, s in summary.items():
        d = s["coverage"]
        r = ratios.get(f"{m}_over_exact", {}).get("mean")
        lines.append(
            f"| {m} | {d['n']} | {d['mean']:.3f} | {d['sd']:.3f} | {d['median']:.3f} | "
            f"[{d['ci95_low']:.3f}, {d['ci95_high']:.3f}] | "
            f"{'n/a' if r is None else f'{r:.4f}'} | {s['seconds']['mean']:.4f} |")
    lines += ["", "## 与 A′ 的配对检验（Wilcoxon + 效应量 + Holm 校正）", "",
              "| 方法 | 均值差 | 中位差 | p | p_Holm | 显著 | Cohen's d_z | Cliff's δ | 效应档位 |",
              "|---|---:|---:|---:|---:|:---:|---:|---:|---|"]
    for m, s in summary.items():
        t = s.get("vs_A_prime")
        if not t or "p_value" not in t:
            continue
        h = correction.get("items", {}).get(m, {})
        lines.append(
            f"| {m} | {t['mean_diff']:.3f} | {t['median_diff']:.3f} | {t['p_value']:.4g} | "
            f"{h.get('p_holm', float('nan')):.4g} | {'是' if h.get('significant') else '否'} | "
            f"{t['dz']:.3f} | {t['cliffs_delta']:.3f} | {S.effect_label(t['cliffs_delta'])} |")
    lines += ["", "## 读法", "",
              "* A′ 应接近 exact（真实 T-Drive 上比值 ≈0.95）；",
              "* `coverage_greedy`/`cost_greedy`/`random` 是 P109 要求的对照，用于说明"
              "「密度归一 + 局部搜索」各自的贡献；",
              "* 所有 p 值经 Holm 校正；效应量给 d_z 与 Cliff's δ 两种。"]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(json.dumps({k: v["coverage"] for k, v in summary.items()}, ensure_ascii=False)[:800])
    print("wrote", stem + ".json")
    print("wrote", stem + ".md")


if __name__ == "__main__":
    main()
