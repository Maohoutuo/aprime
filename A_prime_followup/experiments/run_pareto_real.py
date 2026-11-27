# -*- coding: utf-8 -*-
"""可行性—覆盖 Pareto 与多资源预算的实验入口。"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import types
from typing import Dict, List, Tuple

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))

import aprime  # noqa: F401,E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.provenance import stamp  # noqa: E402
from aprime.solvers.exact import exact  # noqa: E402
from aprime.solvers.greedy import solve  # noqa: E402
from mapus.data.instances import make_mapus_instance  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="tdrive_small")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--source", default="tdrive")
    ap.add_argument("--urban", default="osm", choices=["osm", "synthetic"])
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--theta", default="0,0.3,0.5,0.7,0.9")
    args = ap.parse_args()
    thetas = [float(t) for t in args.theta.split(",") if t.strip()]

    rows: List[dict] = []
    for i in range(args.n):
        inst = make_mapus_instance(args.setting, i, source=args.source,
                                   urban_source=args.urban)
        cands = build_candidates(inst, k=args.k, seed=args.seed + i)
        for theta in thetas:
            prob = make_problem(inst, cands,
                                APrimeConfig(theta=theta, budget_kind="steps",
                                             k_cand=args.k))
            sel, _ = solve(prob, with_ls=True)
            opt = exact(prob, time_limit=20.0)[0] if len(prob.eligible) <= 180 else sel
            rec = prob.evaluate(sel, label="A_prime")
            rec.update({"instance": i, "theta": theta,
                        "opt_coverage": prob.coverage(opt),
                        "ratio": (prob.coverage(sel) / max(1, prob.coverage(opt))),
                        "source": args.source,
                        "provenance": stamp({}, instance=inst).get("provenance")})
            rows.append(rec)

    # 每个 θ 的平均可行率/覆盖率/公平可用率，给 Pareto 图表提供无绘图库的数据表。
    summary = []
    for theta in sorted({r["theta"] for r in rows}):
        part = [r for r in rows if r["theta"] == theta]
        summary.append({
            "theta": theta,
            "feasibility_rate": sum(bool(r["feasible"]) for r in part) / len(part),
            "coverage_mean": sum(r["coverage"] for r in part) / len(part),
            "coverage_ratio_mean": sum(r["ratio"] for r in part) / len(part),
            "eligible_workers_mean": sum(r["n_eligible_workers"] for r in part) / len(part),
            "satisfaction_min_mean": sum(r["pss_min"] for r in part) / len(part),
        })

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, "pareto_tdrive_small")
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"rows": rows, "summary": summary}, fh, ensure_ascii=False, indent=2)
    lines = ["# 真实 T-Drive：覆盖—满意度—可行率 Pareto 数据", "",
             f"数据源：`{args.source}`，城市属性：`{args.urban}`，实例：{args.n}，候选路线：{args.k}", "",
             "| θ | 可行率 | 平均覆盖 | 平均 A′/OPT | 平均合法参与者 | 平均最低满意度 |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['theta']:.1f} | {r['feasibility_rate']:.3f} | {r['coverage_mean']:.2f} | "
                     f"{r['coverage_ratio_mean']:.3f} | {r['eligible_workers_mean']:.2f} | "
                     f"{r['satisfaction_min_mean']:.3f} |")
    lines += ["", "该表用于绘制覆盖—满意度—可行率 Pareto 前沿；真实轨迹与合成属性必须在论文中分开表述。"]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", stem + ".json")
    print("wrote", stem + ".md")


if __name__ == "__main__":
    main()
