# -*- coding: utf-8 -*-
"""预算 B 扫描（研究路线 §7-C「待补做：预算 B 扫描，至少覆盖低、中、高预算」）。

    py -3.14 experiments\run_budget_sweep.py --n 10 --scales 0.4,0.6,0.8,1.0,1.2,1.6,2.0

回答三个问题：

1. **覆盖率随预算如何增长**——是否很快饱和（预算不是瓶颈）还是持续上升；
2. **κ=1 硬比例配额在哪个预算点开始买得起**——可行率的相变位置；
3. **A′（无配额）与 QG（硬下界）的覆盖差随预算如何变化**——
   预算宽时公平代价是否变小。

预算用**相对倍率**表示：倍率 1.0 = 恰好满足 κ=1 下界所需的最低成本（与 P2/P5 同口径），
因此曲线在 1.0 处的可行率应当是判据，而不是任意尺度。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))
sys.path.insert(0, _HERE)

import aprime  # noqa: F401,E402
from aprime import groups as G  # noqa: E402
from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.availability import require_available  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.provenance import stamp  # noqa: E402
from aprime.quota import QuotaSpec, max_feasible_kappa  # noqa: E402
from aprime.solvers.greedy import solve  # noqa: E402
from mapus.data.instances import make_mapus_instance  # noqa: E402

from run_pareto_quota import hard_floors, need_cost, quota_greedy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="tdrive_small")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--target-k", type=int, default=12)
    ap.add_argument("--theta", default="0,0.3,0.6")
    ap.add_argument("--scales", default="0.4,0.6,0.8,1.0,1.2,1.6,2.0",
                    help="相对 κ=1 最低成本倍率，覆盖低/中/高预算")
    ap.add_argument("--source", default="tdrive")
    ap.add_argument("--urban", choices=["osm", "synthetic"], default="osm")
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()
    require_available("E1.1")
    thetas = [float(x) for x in args.theta.split(",") if x.strip()]
    scales = [float(x) for x in args.scales.split(",") if x.strip()]

    rows: List[dict] = []
    for i in range(args.n):
        inst = make_mapus_instance(args.setting, i, source=args.source,
                                   urban_source=args.urban)
        cands = build_candidates(inst, k=args.k, seed=311 + i)
        for theta in thetas:
            base = make_problem(inst, cands,
                                APrimeConfig(theta=theta, k_cand=args.k,
                                             budget=1e12, budget_kind="steps"))
            group_of = G.capability_groups(base, scheme="value")
            share = dict(G.group_shares(group_of))
            if not share:
                continue
            floors_full = hard_floors(base, group_of, args.target_k, 1.0)
            need = need_cost(base, group_of, floors_full)
            default_budget = make_problem(
                inst, cands, APrimeConfig(theta=theta, k_cand=args.k)).budget
            for mult in scales:
                budget = need * mult if need > 0 else default_budget
                prob = make_problem(inst, cands,
                                    APrimeConfig(theta=theta, k_cand=args.k,
                                                 budget=budget, budget_kind="steps"))
                spec = QuotaSpec(lower=floors_full)
                t0 = time.perf_counter()
                diag = D.diagnose(prob, spec, group_of, explain=False)
                diag_t = time.perf_counter() - t0
                kap = max_feasible_kappa(prob, group_of, args.target_k, share=share)
                t0 = time.perf_counter()
                sel_a, _ = solve(prob, with_ls=False)
                a_t = time.perf_counter() - t0
                cov_a = prob.coverage(sel_a)
                # QG：配额可行则用原规格；否则先削减到最小可行规格再求解，
                # 保证"覆盖"是**可兑现方案**的覆盖，而不是不可行规格的空谈。
                spec_used = spec
                relaxed = 0
                if not diag.feasible:
                    rel = D.minimum_relaxation(prob, spec, group_of)
                    red = (rel.get("quota") or {}).get("reduction_by_group") or {}
                    if red:
                        spec_used = QuotaSpec(
                            lower={g: max(0, spec.lower_of(g) - int(red.get(g, 0)))
                                   for g in spec.groups})
                        relaxed = int(sum(red.values()))
                sel_q, info_q = quota_greedy(prob, spec_used, group_of,
                                             max_k=args.target_k)
                # 原规格不可行且"削减配额"这一维度救不回来时（瓶颈是预算），
                # QG 在硬下界下**无解**。此时必须记为 None（不可用），
                # 不能记 0——0 会被误读成"QG 覆盖能力差"，而事实是该预算下
                # 硬配额根本没有可行解。
                qg_available = bool(diag.feasible or relaxed > 0)
                rows.append({
                    "instance": i, "theta": theta, "mult": mult,
                    "budget": round(float(prob.budget), 3),
                    "need": round(need, 3),
                    "n_eligible": len(prob.eligible),
                    "quota_feasible": bool(diag.feasible),
                    "kappa_eff": kap,
                    "coverage_A": cov_a,
                    "coverage_QG": info_q["coverage"] if qg_available else None,
                    "qg_available": qg_available,
                    "gap_A": G.gqc_gap(sel_a, group_of),
                    "gap_QG": G.gqc_gap(sel_q, group_of) if qg_available else None,
                    "qg_relaxed": relaxed,
                    "diag_time": round(diag_t, 4),
                    "a_time": round(a_t, 4),
                    "provenance": stamp({}, instance=inst).get("provenance"),
                })

    def agg(part, key):
        vals = [r[key] for r in part if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    summary = []
    for theta in thetas:
        for mult in scales:
            part = [r for r in rows if r["theta"] == theta and r["mult"] == mult]
            if not part:
                continue
            qg_part = [r for r in part if r["qg_available"]]
            summary.append({
                "theta": theta, "mult": mult, "n": len(part),
                "budget_mean": round(agg(part, "budget"), 3),
                "quota_feasible_rate": sum(r["quota_feasible"] for r in part) / len(part),
                "n_eligible_mean": round(agg(part, "n_eligible"), 1),
                "kappa_eff_mean": round(agg(part, "kappa_eff"), 4),
                "coverage_A": round(agg(part, "coverage_A"), 3),
                "qg_available_rate": len(qg_part) / len(part),
                "coverage_QG": (round(agg(qg_part, "coverage_QG"), 3) if qg_part else None),
                # 配对口径：A′ 只在 QG 可用的同一批格子上平均，
                # 否则 coverage_A（全部格）与 coverage_QG（仅可用格）不可比。
                "coverage_A_paired": (round(agg(qg_part, "coverage_A"), 3)
                                      if qg_part else None),
                "gap_A": round(agg(part, "gap_A"), 4),
                "gap_QG": (round(agg(qg_part, "gap_QG"), 4) if qg_part else None),
                "qg_relaxed_mean": round(agg(part, "qg_relaxed"), 2),
            })

    os.makedirs(args.out_dir, exist_ok=True)
    stem_name = "budget_sweep_tdrive" if args.source == "tdrive" else f"budget_sweep_{args.source}"
    stem = os.path.join(args.out_dir, stem_name)
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, ensure_ascii=False, indent=2)

    lines = [
        f"# 预算 B 扫描（source=`{args.source}`，设置 `{args.setting}`）", "",
        f"实例 {args.n}，θ∈{thetas}，预算倍率 {scales}"
        f"（1.0 = 恰好满足 κ=1 下界所需最低成本），候选 k={args.k}。", "",
        "## 预算 × 可行率 × 覆盖 × κ_eff", "",
        "| θ | 倍率 | 平均预算 | κ=1 可行率 | 平均合法人 | κ_eff 均值 | "
        "覆盖 A′ | QG 可用率 | 覆盖 A′(配对) | 覆盖 QG | 偏差 A′ | 偏差 QG | QG 平均削减 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        cov_q = "—" if s["coverage_QG"] is None else f"{s['coverage_QG']:.2f}"
        cov_ap = "—" if s["coverage_A_paired"] is None else f"{s['coverage_A_paired']:.2f}"
        gap_q = "—" if s["gap_QG"] is None else f"{s['gap_QG']:.4f}"
        lines.append(
            f"| {s['theta']:.1f} | {s['mult']:.1f} | {s['budget_mean']:.1f} | "
            f"{s['quota_feasible_rate']:.2f} | {s['n_eligible_mean']} | "
            f"{s['kappa_eff_mean']:.3f} | {s['coverage_A']:.2f} | "
            f"{s['qg_available_rate']:.2f} | {cov_ap} | {cov_q} | "
            f"{s['gap_A']:.4f} | {gap_q} | {s['qg_relaxed_mean']:.2f} |")
    lines += [
        "", "## 读法", "",
        "* **可行率相变**：κ=1 硬比例配额在倍率 ≥1.0 处应转为可行；<1.0 处的 0 可行率"
        "是定义层不可行（配额买不起），不是算法失败；",
        "* **覆盖饱和**：若覆盖在倍率 1.0 之后基本不再上升，说明瓶颈已从预算转回候选质量；",
        "* **可行率与预算脱钩**：若某 θ 档在倍率放大到 2.0 后可行率仍停在同一个值、"
        "且 κ_eff 也不再上升，说明该档的不可行**不是预算问题**，而是合法池本身"
        "凑不齐各组下界——这类格子任何加预算都救不回来，必须靠降 θ 或降配额；",
        "* **覆盖 A′(配对)** 与**覆盖 QG** 才可直接比较：两者只在 QG 可用的同一批格子上平均。"
        "用「覆盖 A′」（全部格）去比「覆盖 QG」（仅可用格）是不对等比较，会伪造出"
        "“QG 覆盖更高”的假象；",
        "* **公平代价随预算**：比较 A′ 与 QG 的覆盖差在不同预算下的变化——差距收敛说明"
        "「公平代价」在宽松预算下会变小，紧预算下代价才显著；",
        "* **QG 可用率 <1.0 表示硬下界在该预算下无解**（表中覆盖 QG 记为「—」）。"
        "此时瓶颈是预算而不是配额，所以 `minimum_relaxation` 的配额维度救不回来；"
        "把这种情况记成覆盖 0 会被误读成“QG 性能差”，必须显式区分；",
        "* QG 平均削减 >0 的格子表示原配额不可行、求解前已削减到最小可行规格。",
        "",
        f"真实轨迹来源 `{args.source}`；城市属性 `{args.urban}`；偏好恒合成——"
        "三层来源见各格 `provenance`。",
    ]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print(json.dumps(summary, ensure_ascii=False)[:1200])
    print("wrote", stem + ".json")
    print("wrote", stem + ".md")


if __name__ == "__main__":
    main()
