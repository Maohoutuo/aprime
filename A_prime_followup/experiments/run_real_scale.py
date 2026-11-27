# -*- coding: utf-8 -*-
"""P5：大规模真实数据（T-Drive dense）上的可行性诊断、κ_eff 与耗时。

    py -3.14 experiments\run_real_scale.py --workers 60,120,240,480 --instances 2

与 P1（tdrive_small，9–77 合法人）不同，这里用 `make_dense_instance` 放大到
数百名**真实** T-Drive 参与者（同一 32×32 网格）。通过**预算档位**（相对
"满足 κ=1 下界所需最低成本"的比例）制造压力，回答：

1. 可行率随规模与预算档位如何变化（大规模是否更易满足比例配额）；
2. κ_eff 的分布（预算能承受的最大比例下界）；
3. 诊断后端（枚举 vs MILP）与耗时——大规模下可行性诊断是否仍毫秒级；
4. GQC 的 κ 压缩比例随规模变化。

可行性层（不重跑完整 Pareto，后者见 P2）。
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

import aprime  # noqa: F401,E402
from aprime import groups as G  # noqa: E402
from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.availability import require_available  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.dense import make_dense_instance  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.provenance import stamp  # noqa: E402
from aprime.quota import (QuotaSpec, eligible_cost_map, max_feasible_kappa,  # noqa: E402
                          proportional_floors)
from aprime.solvers import gqc as GQC  # noqa: E402


def need_cost(prob, group_of: Dict[str, str], floors: Dict[str, int]) -> float:
    costs = eligible_cost_map(prob)
    total = 0.0
    for g, L in floors.items():
        if L <= 0:
            continue
        pool = sorted(costs[w] for w in costs if group_of.get(w) == g)
        total += float(sum(pool[:L]))
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="large")
    ap.add_argument("--dataset", default="tdrive",
                    help="tdrive | porto | geolife（对应 SETTINGS 的 dataset 键）")
    ap.add_argument("--workers", default="60,120,240,480")
    ap.add_argument("--instances", type=int, default=2)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--target-k", type=int, default=12)
    ap.add_argument("--theta", default="0.3,0.6,0.9")
    ap.add_argument("--tiers", default="0.5,0.8,1.0,1.3")
    ap.add_argument("--source", default="tdrive")
    ap.add_argument("--urban", choices=["osm", "synthetic"], default="osm")
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()
    require_available("E1.1")
    workers_list = [int(x) for x in args.workers.split(",") if x.strip()]
    thetas = [float(x) for x in args.theta.split(",") if x.strip()]
    tiers = [float(x) for x in args.tiers.split(",") if x.strip()]

    rows: List[dict] = []
    for n_workers in workers_list:
        for idx in range(args.instances):
            tb = time.perf_counter()
            try:
                inst = make_dense_instance(dataset=args.dataset, scale=args.scale,
                                           n_workers=n_workers, source=args.source,
                                           urban_source=args.urban, index=idx)
            except Exception as exc:  # noqa: BLE001
                rows.append({"n_workers": n_workers, "instance": idx,
                             "error": repr(exc)})
                continue
            cands = build_candidates(inst, k=args.k, seed=900 + idx)
            build_time = time.perf_counter() - tb
            for theta in thetas:
                # 用大预算建 problem 只为拿 eligible / group_of / share（eligible 与预算无关）
                base = make_problem(inst, cands,
                                    APrimeConfig(theta=theta, k_cand=args.k,
                                                 budget=1e12, budget_kind="steps"))
                group_of = G.capability_groups(base, scheme="value")
                share = dict(G.group_shares(group_of))
                if not share:
                    continue
                k0 = args.target_k
                floors_full = proportional_floors(share, k0, 1.0)
                need = need_cost(base, group_of, floors_full)
                default_budget = make_problem(
                    inst, cands, APrimeConfig(theta=theta, k_cand=args.k)).budget
                for tier in tiers:
                    budget = need * tier if need > 0 else default_budget
                    prob = make_problem(inst, cands,
                                        APrimeConfig(theta=theta, k_cand=args.k,
                                                     budget=budget, budget_kind="steps"))
                    t0 = time.perf_counter()
                    kap = max_feasible_kappa(prob, group_of, k0, share=share)
                    tau_kappa = time.perf_counter() - t0
                    spec1 = QuotaSpec(lower=floors_full)
                    t0 = time.perf_counter()
                    diag = D.diagnose(prob, spec1, group_of, explain=False)
                    tau_diag = time.perf_counter() - t0
                    nodes = D.enum_nodes(prob, prob.eligible)
                    backend = "enum" if nodes <= 200_000 else "ilp"
                    t0 = time.perf_counter()
                    _sel, info_g = GQC.gqc_greedy(
                        prob, GQC.GQCParams(kappa=1.0, target_k=k0, min_rep=0))
                    tau_gqc = time.perf_counter() - t0
                    rows.append({
                        "n_workers": n_workers, "instance": idx, "theta": theta,
                        "tier": tier, "scale": args.scale,
                        "budget": round(float(prob.budget), 3),
                        "need": round(need, 3),
                        "n_candidates": len(cands), "n_eligible": len(prob.eligible),
                        "kappa_eff": kap, "quota_feasible": diag.feasible,
                        "diag_status": diag.status, "backend": backend,
                        "enum_nodes": nodes,
                        "gqc_floor_ok": bool(info_g.get("floor_ok")),
                        "gqc_kappa_eff": info_g.get("kappa_eff"),
                        "gqc_k0": info_g.get("k0"),
                        "build_time": round(build_time, 3),
                        "kappa_time": round(tau_kappa, 4),
                        "diag_time": round(tau_diag, 4),
                        "gqc_time": round(tau_gqc, 4),
                        "provenance": stamp({}, instance=inst).get("provenance"),
                    })

    # 汇总：按 (n_workers, tier)
    summary = []
    for n_workers in workers_list:
        for tier in tiers:
            part = [r for r in rows
                    if r.get("n_workers") == n_workers and r.get("tier") == tier
                    and "error" not in r]
            if not part:
                continue
            kaps = [r["kappa_eff"] for r in part]
            summary.append({
                "n_workers": n_workers, "tier": tier, "n": len(part),
                "feasible_rate": sum(r["quota_feasible"] for r in part) / len(part),
                "backend_ilp": sum(r["backend"] == "ilp" for r in part),
                "kappa_eff_mean": round(sum(kaps) / len(kaps), 4),
                "kappa_eff_min": round(min(kaps), 4),
                "kappa_eff_max": round(max(kaps), 4),
                "gqc_floor_ok_rate": sum(r["gqc_floor_ok"] for r in part) / len(part),
                "gqc_kappa_eff_mean": round(
                    sum((r["gqc_kappa_eff"] or 0) for r in part) / len(part), 4),
                "mean_eligible": round(sum(r["n_eligible"] for r in part) / len(part), 1),
                "max_diag_time": round(max(r["diag_time"] for r in part), 4),
                "mean_diag_time": round(sum(r["diag_time"] for r in part) / len(part), 4),
                "mean_build_time": round(
                    sum(r["build_time"] for r in part) / len(part), 3),
            })

    os.makedirs(args.out_dir, exist_ok=True)
    stem_name = "real_scale_feasibility" if args.source == "tdrive" else f"real_scale_feasibility_{args.source}"
    stem = os.path.join(args.out_dir, stem_name)
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, ensure_ascii=False, indent=2)

    lines = [
        f"# P5：大规模真实 {args.source}（dense）可行性诊断", "",
        f"scale=`{args.scale}`，source=`{args.source}`，urban=`{args.urban}`，"
        f"θ∈{thetas}，预算档位 {tiers}（相对满足 κ=1 下界的最低成本），"
        f"实例/规模={args.instances}，候选 k={args.k}。", "",
        "## 规模 × 预算档位 × 可行率 × κ_eff × 耗时", "",
        "| 参与者 | 档位 | 格数 | 可行率 | 平均合法人 | κ_eff 均值 | κ_eff 范围 | "
        "GQC floor_ok | GQC κ_eff 均值 | MILP 后端 | 诊断均值(s) | 诊断最大(s) |",
        "|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        lines.append(
            f"| {s['n_workers']} | {s['tier']:.1f} | {s['n']} | {s['feasible_rate']:.2f} | "
            f"{s['mean_eligible']} | {s['kappa_eff_mean']:.3f} | "
            f"[{s['kappa_eff_min']:.3f}, {s['kappa_eff_max']:.3f}] | "
            f"{s['gqc_floor_ok_rate']:.2f} | {s['gqc_kappa_eff_mean']:.3f} | "
            f"{s['backend_ilp']} | {s['mean_diag_time']:.4f} | {s['max_diag_time']:.4f} |")
    lines += [
        "", "## 读法", "",
        "* 可行率：κ=1 硬比例配额在不同规模/预算档位下是否满足；",
        "* κ_eff：预算能承受的最大比例下界，随规模/预算档位的变化；",
        "* MILP 后端格数：需要走 MILP（而非枚举）的格数，配合诊断耗时说明"
        "大规模可行性诊断的耗时**分布**——注意看「诊断最大(s)」而非只看均值："
        "个别 MILP 实例会出现离群（本表最大值列已如实给出），"
        "因此不能笼统宣称\"全部毫秒级\"，应报告「多少比例的格子 ≤ 阈值」。",
        "",
        "真实轨迹来源 " + args.source + "；城市属性 " + args.urban
        + "；偏好恒合成——三层来源见各格 `provenance`。",
    ]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(json.dumps(summary, ensure_ascii=False)[:1800])
    print("wrote", stem + ".json")
    print("wrote", stem + ".md")


if __name__ == "__main__":
    main()