# -*- coding: utf-8 -*-
"""E-PARETO：κ × slack 的覆盖—配额偏差—排除差 Pareto（研究路线 §7-D 的 P115）。

    py -3.14 experiments\run_pareto_kappa_slack.py --n 20

GQC 的两个「公平旋钮」：

* ``kappa``：比例下界松紧（1.0 = 严格按人数份额）；
* ``slack``：允许下界整体下调的名额数（>0 时覆盖优先）。

对每个 (θ, κ, slack) 格子，记录覆盖、`gqc_gap`（名额 vs 人数份额）、
`cfi_gap`（名额 vs 能力份额）、`exclusion_gap`（低能力组排除率 − 高能力组）、
`floor_ok` 与 `kappa_eff`。输出 json/md 与三维 Pareto 图
（横轴 gqc_gap、纵轴覆盖、点色深 = exclusion_gap）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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
from mapus.data.instances import make_mapus_instance  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="tdrive_small")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--target-k", type=int, default=12)
    ap.add_argument("--theta", default="0,0.3,0.6")
    ap.add_argument("--kappas", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--slacks", default="0,1,2")
    ap.add_argument("--source", default="tdrive")
    ap.add_argument("--urban", choices=["osm", "synthetic"], default="osm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()
    require_available("E1.1")
    thetas = [float(x) for x in args.theta.split(",") if x.strip()]
    kappas = [float(x) for x in args.kappas.split(",") if x.strip()]
    slacks = [int(x) for x in args.slacks.split(",") if x.strip()]

    rows: List[dict] = []
    for i in range(args.n):
        inst = make_mapus_instance(args.setting, i, source=args.source,
                                   urban_source=args.urban)
        cands = build_candidates(inst, k=args.k, seed=args.seed + i)
        for theta in thetas:
            prob = make_problem(inst, cands, APrimeConfig(theta=theta, k_cand=args.k))
            group_of = G.capability_groups(prob, scheme="value")
            if not group_of:
                continue
            for kappa in kappas:
                for slack in slacks:
                    params = GQC.GQCParams(kappa=kappa, slack=slack,
                                           target_k=args.target_k, min_rep=0)
                    sel, info = GQC.gqc_greedy(prob, params)
                    rep = fairness_report(prob, sel, grid=(inst.nx, inst.ny),
                                          covered_cells=prob.covered(sel))
                    rows.append({
                        "instance": i, "theta": theta, "kappa": kappa, "slack": slack,
                        "coverage": info["coverage"],
                        "gqc_gap": round(info["gqc_gap"], 4),
                        "cfi_gap": rep["cfi_gap"],
                        "exclusion_gap": rep["exclusion_gap"],
                        "jain_feasible": rep["jain_feasible"],
                        "floor_ok": bool(info["floor_ok"]),
                        "kappa_eff": info.get("kappa_eff"),
                        "n_selected": len(sel),
                        "provenance": stamp({}, instance=inst).get("provenance"),
                    })
        if (i + 1) % 10 == 0:
            print(f"[inst {i+1}/{args.n}]", flush=True)

    # 汇总：按 (theta, kappa, slack)
    summary = {}
    for theta in thetas:
        for kappa in kappas:
            for slack in slacks:
                part = [r for r in rows if r["theta"] == theta
                        and r["kappa"] == kappa and r["slack"] == slack]
                if not part:
                    continue
                summary[f"θ{theta}_κ{kappa}_s{slack}"] = {
                    "theta": theta, "kappa": kappa, "slack": slack, "n": len(part),
                    "coverage": S.describe([r["coverage"] for r in part]),
                    "gqc_gap": S.describe([r["gqc_gap"] for r in part]),
                    "cfi_gap": S.describe([r["cfi_gap"] for r in part]),
                    "exclusion_gap": S.describe([r["exclusion_gap"] for r in part]),
                    "jain_feasible": S.describe([r["jain_feasible"] for r in part]),
                    "floor_ok_rate": round(sum(r["floor_ok"] for r in part) / len(part), 4),
                    "kappa_eff_mean": round(
                        sum((r["kappa_eff"] or 0) for r in part) / len(part), 4),
                }

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, "pareto_kappa_slack")
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"setting": args.setting, "n": args.n, "thetas": thetas,
                   "kappas": kappas, "slacks": slacks,
                   "summary": summary, "rows": rows}, fh, ensure_ascii=False, indent=2)

    lines = [
        "# κ × slack Pareto（研究路线 §7-D P115）", "",
        f"实例 {args.n}，θ∈{thetas}，κ∈{kappas}，slack∈{slacks}。", "",
        "| θ | κ | slack | 覆盖 | gqc_gap↓ | cfi_gap↓ | exclusion_gap↓ | floor_ok | κ_eff |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary.values():
        lines.append(
            f"| {s['theta']:.1f} | {s['kappa']:.2f} | {s['slack']} | "
            f"{s['coverage']['mean']:.2f} | {s['gqc_gap']['mean']:.3f} | "
            f"{s['cfi_gap']['mean']:.3f} | {s['exclusion_gap']['mean']:.3f} | "
            f"{s['floor_ok_rate']:.2f} | {s['kappa_eff_mean']:.3f} |")
    lines += ["", "## 读法", "",
              "* κ↓ / slack↑ → 覆盖↑ 且 `gqc_gap`↑（公平让步换效率），但 `exclusion_gap` 未必同步；",
              "* `floor_ok` 在 slack>0 时按松弛后的下界判定，因此 κ=1,slack=0 才是严格承诺；",
              "* 该表是 §3.4 Pareto 图的完整三维数据源。"]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # 三维散点图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(thetas), figsize=(4.2 * len(thetas), 3.6),
                                 squeeze=False)
        cmap = plt.cm.viridis
        for ax, theta in zip(axes[0], thetas):
            part = [r for r in rows if r["theta"] == theta]
            xs = [r["gqc_gap"] for r in part]
            ys = [r["coverage"] for r in part]
            cs = [r["exclusion_gap"] for r in part]
            sc = ax.scatter(xs, ys, c=cs, cmap=cmap, s=16, alpha=0.75)
            ax.set_title(f"θ={theta:.2f}")
            ax.set_xlabel("quota gap (L1)")
            ax.set_ylabel("coverage")
        fig.colorbar(sc, ax=list(axes[0]), label="exclusion gap", shrink=0.85)
        fig.tight_layout()
        png = stem + ".png"
        fig.savefig(png, dpi=160)
        plt.close(fig)
        print("wrote", png)
    except Exception as exc:  # noqa: BLE001
        print("plot skipped:", exc)

    print("wrote", stem + ".json")
    print("wrote", stem + ".md")


if __name__ == "__main__":
    main()
