# -*- coding: utf-8 -*-
"""真实 T-Drive 上的可行性/GQC 诊断（P1）。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))

import aprime  # noqa: F401,E402
from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.availability import require_available  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import THETA_GRID, APrimeConfig  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.provenance import stamp  # noqa: E402
from aprime.quota import spec_from_gqc  # noqa: E402
from aprime.solvers import gqc as GQC  # noqa: E402
from aprime import groups as G  # noqa: E402
from mapus.data.instances import make_mapus_instance  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="tdrive_small")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--theta", default=",".join(str(x) for x in THETA_GRID))
    ap.add_argument("--budget-kind", choices=["steps", "count"], default="steps")
    ap.add_argument("--source", default="tdrive")
    ap.add_argument("--urban", choices=["osm", "synthetic"], default="osm")
    ap.add_argument("--target-k", type=int, default=12)
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()
    require_available("E1.1")
    thetas = [float(x) for x in args.theta.split(",") if x.strip()]

    rows = []
    for i in range(args.n):
        inst = make_mapus_instance(args.setting, i, source=args.source,
                                   urban_source=args.urban)
        cands = build_candidates(inst, k=args.k, seed=101 + i)
        for theta in thetas:
            prob = make_problem(inst, cands,
                                APrimeConfig(theta=theta, budget_kind=args.budget_kind,
                                             k_cand=args.k))
            params = GQC.GQCParams(kappa=1.0, target_k=args.target_k, min_rep=1)
            sel, info = GQC.gqc_solve(prob, params)
            group_of = G.capability_groups(prob, scheme=params.scheme)
            spec, _, meta = spec_from_gqc(prob, params)
            diag = D.diagnose(prob, spec, group_of, explain=True)
            rows.append({
                "instance": i, "theta": theta, "budget_kind": args.budget_kind,
                "n_candidates": len(cands), "n_eligible": len(prob.eligible),
                "gqc_k0": info.get("k0"), "kappa_eff": info.get("kappa_eff"),
                "floor": info.get("floor"), "floor_ok": info.get("floor_ok"),
                "gqc_quota_feasible": diag.feasible, "diag_status": diag.status,
                "diag_reasons": [r.get("kind") for r in diag.reasons],
                "relaxations": diag.relaxations,
                "coverage": prob.coverage(sel), "gqc_gap": info.get("gqc_gap"),
                "provenance": stamp({}, instance=inst).get("provenance"),
            })

    def count(key):
        return Counter(r.get(key) for r in rows)

    status = Counter(r["diag_status"] for r in rows)
    reasons = Counter(reason for r in rows for reason in r["diag_reasons"])
    floors = Counter()
    for r in rows:
        if r["floor_ok"] and r["gqc_quota_feasible"]:
            floors["ok"] += 1
        elif r["floor_ok"] is None:
            floors["floor_ok_missing"] += 1
        elif not r["floor_ok"] and r["gqc_quota_feasible"]:
            floors["algorithm_failure"] += 1
        elif not r["floor_ok"] and not r["gqc_quota_feasible"]:
            floors["problem_infeasible"] += 1
        else:
            floors["implementation_bug"] += 1

    summary = {"n": len(rows), "status": dict(status), "reasons": dict(reasons),
               "floor_quadrants": dict(floors),
               "kappa_relaxed": sum((r["kappa_eff"] or 1) < 0.999 for r in rows),
               "kappa_zero": sum((r["kappa_eff"] or 0) <= 0 for r in rows),
               "source": args.source, "urban": args.urban}
    os.makedirs(args.out_dir, exist_ok=True)
    stem_name = "real_tdrive_feasibility" if args.source == "tdrive" else f"real_{args.source}_feasibility"
    stem = os.path.join(args.out_dir, stem_name)
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, ensure_ascii=False, indent=2)

    _label = {"tdrive": "T-Drive", "porto": "Porto Taxi", "geolife": "GeoLife"}.get(args.source, args.source)
    lines = [f"# 真实 {_label}：可行性、GQC 配额与最小松弛", "",
             f"实例：{args.n}，θ 档：{len(thetas)}，预算口径：`{args.budget_kind}`，"
             f"worker：`{args.source}`，urban：`{args.urban}`。", "",
             "## 总结", "",
             f"* 总格数：**{len(rows)}**",
             f"* 诊断状态：`{dict(status)}`",
             f"* 冲突原因：`{dict(reasons)}`",
             f"* GQC 四象限：`{dict(floors)}`",
             f"* κ 被预算压缩：**{summary['kappa_relaxed']}**；κ=0：**{summary['kappa_zero']}**",
             "", "## θ 汇总", "",
             "| θ | 格数 | 平均合法人数 | 配额可行率 | floor 满足率 | 平均覆盖 |",
             "|---:|---:|---:|---:|---:|---:|"]
    for theta in sorted(set(thetas)):
        part = [r for r in rows if r["theta"] == theta]
        lines.append(f"| {theta:.1f} | {len(part)} | "
                     f"{sum(r['n_eligible'] for r in part) / len(part):.2f} | "
                     f"{sum(1 for r in part if r['gqc_quota_feasible']) / len(part):.3f} | "
                     f"{sum(1 for r in part if r['floor_ok']) / len(part):.3f} | "
                     f"{sum(r['coverage'] for r in part) / len(part):.2f} |")
    lines += ["", "## 解释", "",
              "`floor_ok=False` 只有在 `gqc_quota_feasible=True` 时才算算法失败；"
              "若问题本身不可行，则归因于配额/预算/阈值定义，不归因于 GQC 实现。",
              "结果的 provenance 明确记录 worker、urban 与 profiles 三层来源。"]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(json.dumps(summary, ensure_ascii=False))
    print("wrote", stem + ".json")
    print("wrote", stem + ".md")


if __name__ == "__main__":
    main()
