# -*- coding: utf-8 -*-
"""公平结论的稳健性：分组口径 × 群体比例 × 能力异质度 × θ（研究路线 §7-D）。

    py -3.14 experiments\run_fairness_sensitivity.py --n 8 --theta 0,0.3

§7-D 要求「改变群体数、群体比例、能力异质性和候选路线数，检验公平收益是否稳定」。
本脚本直接检验论文 §3.9 的核心主张：

    capability_share（能力份额）把低能力组结构性挤出，exclusion_gap 显著高于
    person_share（人数份额）。

若这个结论只在**一种分组口径、一种群体比例、一种异质度**下成立，它就不可信。
因此在下列网格上逐格重算，并统计主张**成立的比例**：

* **分组口径** `scheme`：value / quantile / quantile_tied / adaptive
  （value 按能力值分档，quantile 按名次分档，quantile_tied 保证同能力不拆组，
   adaptive 按分布形状自动选）
* **群体比例** `edges`：quantile 系用 (0.20,0.80)/(0.30,0.70)/(0.40,0.60) 三档，
  即"两端厚 vs 均衡 vs 中间厚"；value/adaptive 由能力值决定，不受 edges 影响
* **能力异质度** `phi`：0 / 0.95
* **阈值** θ：0 / 0.3

判定口径（关键）：`exclusion_gap(capability_share) > exclusion_gap(person_share)`
在多少比例的格子里成立；同时报两者覆盖差，说明"公平冲突"是否伴随覆盖代价。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EXPDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))
sys.path.insert(0, _EXPDIR)

import aprime  # noqa: F401,E402
from aprime import groups as G  # noqa: E402
from aprime.analysis.fairness import fairness_report  # noqa: E402
from aprime.availability import require_available  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.homogeneity import with_homogeneity  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.provenance import stamp  # noqa: E402
from mapus.data.instances import make_mapus_instance  # noqa: E402

# 复用公平基线脚本里的三个选择器与成本标定，避免「两套实现口径不一致」
_spec = importlib.util.spec_from_file_location(
    "rfb", os.path.join(_EXPDIR, "run_fairness_baselines.py"))
_rfb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rfb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="tdrive_small")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--target-k", type=int, default=12)
    ap.add_argument("--theta", default="0,0.3")
    ap.add_argument("--phis", default="0,0.95")
    ap.add_argument("--schemes", default="value,quantile,quantile_tied,adaptive")
    ap.add_argument("--edges", default="0.2:0.8,0.3:0.7,0.4:0.6",
                    help="分位切点，格式 a:b，逗号分隔（只对 quantile 系生效）")
    ap.add_argument("--budget-mult", type=float, default=1.2)
    ap.add_argument("--source", default="tdrive")
    ap.add_argument("--urban", choices=["osm", "synthetic"], default="osm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()
    require_available("E1.1")
    thetas = [float(x) for x in args.theta.split(",") if x.strip()]
    phis = [float(x) for x in args.phis.split(",") if x.strip()]
    schemes = [x.strip() for x in args.schemes.split(",") if x.strip()]
    edges_list = []
    for tok in args.edges.split(","):
        if not tok.strip():
            continue
        a, b = tok.split(":")
        edges_list.append((float(a), float(b)))

    rows: List[dict] = []
    for phi in phis:
        for i in range(args.n):
            inst = make_mapus_instance(args.setting, i, source=args.source,
                                       urban_source=args.urban)
            inst = with_homogeneity(inst, phi, seed=i + args.seed)
            cands = build_candidates(inst, k=args.k, seed=args.seed + i)
            for theta in thetas:
                probe = make_problem(
                    inst, cands,
                    APrimeConfig(theta=theta, k_cand=args.k, budget=1e12))
                for scheme in schemes:
                    # value / adaptive 忽略 edges，只跑一次（记为 edges=None）
                    edges_used: List[Optional[tuple]] = (
                        edges_list if scheme in ("quantile", "quantile_tied")
                        else [None])
                    for edges in edges_used:
                        if edges is None:
                            group_of = G.capability_groups(probe, scheme=scheme)
                        else:
                            group_of = G.capability_groups(
                                probe, scheme=scheme, edges=edges)
                        if not group_of:
                            continue
                        share = G.group_shares(group_of)
                        k0 = args.target_k
                        person_floors = {g: max(0, int(math.floor(s * k0)))
                                         for g, s in share.items()}
                        caps = {w: sum(1 for c in probe.by_worker[w]
                                       if probe.is_eligible(c))
                                for w in probe.by_worker}
                        cap_by_group: Dict[str, float] = {}
                        for w, g in group_of.items():
                            cap_by_group[g] = cap_by_group.get(g, 0) + caps.get(w, 0)
                        tot_cap = sum(cap_by_group.values()) or 1.0
                        cap_share = {g: v / tot_cap for g, v in cap_by_group.items()}
                        cap_floors = {g: max(0, int(math.floor(cap_share[g] * k0)))
                                      for g in cap_share}
                        need = max(_rfb._need_cost(probe, group_of, person_floors),
                                   _rfb._need_cost(probe, group_of, cap_floors), 1.0)
                        budget = need * args.budget_mult
                        prob = make_problem(
                            inst, cands,
                            APrimeConfig(theta=theta, k_cand=args.k, budget=budget))

                        sel_p = _rfb.quota_greedy_hard(prob, person_floors, group_of, k0)
                        sel_c = _rfb.quota_greedy_hard(prob, cap_floors, group_of, k0)
                        rep_p = fairness_report(prob, sel_p,
                                                grid=(inst.nx, inst.ny),
                                                covered_cells=prob.covered(sel_p))
                        rep_c = fairness_report(prob, sel_c,
                                                grid=(inst.nx, inst.ny),
                                                covered_cells=prob.covered(sel_c))
                        rows.append({
                            "phi": phi, "instance": i, "theta": theta,
                            "scheme": scheme,
                            "edges": None if edges is None else list(edges),
                            "n_groups": len(set(group_of.values())),
                            "n_eligible_workers": len(prob.eligible_workers()),
                            "budget": round(prob.budget, 3),
                            "person_share": {
                                "coverage": prob.coverage(sel_p),
                                "gqc_gap": round(G.gqc_gap(sel_p, group_of), 4),
                                "cfi_gap": rep_p["cfi_gap"],
                                "exclusion_gap": rep_p["exclusion_gap"],
                                "jain_feasible": rep_p["jain_feasible"],
                            },
                            "capability_share": {
                                "coverage": prob.coverage(sel_c),
                                "gqc_gap": round(G.gqc_gap(sel_c, group_of), 4),
                                "cfi_gap": rep_c["cfi_gap"],
                                "exclusion_gap": rep_c["exclusion_gap"],
                                "jain_feasible": rep_c["jain_feasible"],
                            },
                            "provenance": stamp({}, instance=inst).get("provenance"),
                        })

    # ---------------- 稳健性统计 ----------------
    def mean(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None

    def stability(part):
        """在给定格集合上检验核心主张是否成立。"""
        held = [r for r in part
                if r["capability_share"]["exclusion_gap"]
                > r["person_share"]["exclusion_gap"]]
        return {
            "n": len(part),
            "claim_holds_rate": (len(held) / len(part) if part else None),
            "excl_person_mean": mean([r["person_share"]["exclusion_gap"] for r in part]),
            "excl_cap_mean": mean([r["capability_share"]["exclusion_gap"] for r in part]),
            "cov_person_mean": mean([r["person_share"]["coverage"] for r in part]),
            "cov_cap_mean": mean([r["capability_share"]["coverage"] for r in part]),
            "gqc_person_mean": mean([r["person_share"]["gqc_gap"] for r in part]),
            "gqc_cap_mean": mean([r["capability_share"]["gqc_gap"] for r in part]),
        }

    overall = stability(rows)

    # 按 scheme × edges 分组（这是"分组口径 × 群体比例"轴）
    by_scheme: List[dict] = []
    seen = set()
    for r in rows:
        key = (r["scheme"], None if r["edges"] is None else tuple(r["edges"]))
        if key in seen:
            continue
        seen.add(key)
        part = [x for x in rows
                if x["scheme"] == r["scheme"]
                and (None if x["edges"] is None else tuple(x["edges"])) == key[1]]
        st = stability(part)
        st["scheme"] = r["scheme"]
        st["edges"] = r["edges"]
        by_scheme.append(st)

    # 按 phi / theta 分组（异质度与阈值轴）
    by_phi = []
    for phi in phis:
        st = stability([r for r in rows if r["phi"] == phi])
        st["phi"] = phi
        by_phi.append(st)
    by_theta = []
    for theta in thetas:
        st = stability([r for r in rows if r["theta"] == theta])
        st["theta"] = theta
        by_theta.append(st)

    summary = {"overall": overall, "by_scheme": by_scheme,
               "by_phi": by_phi, "by_theta": by_theta,
               "n_cells": len(rows)}

    os.makedirs(args.out_dir, exist_ok=True)
    stem_name = ("fairness_sensitivity_tdrive" if args.source == "tdrive"
                 else f"fairness_sensitivity_{args.source}")
    stem = os.path.join(args.out_dir, stem_name)
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, ensure_ascii=False, indent=2)

    def f3(v):
        return "—" if v is None else f"{v:.3f}"

    lines = [
        f"# 公平结论的稳健性：分组口径 × 群体比例 × 异质度（source=`{args.source}`）", "",
        f"实例 {args.n}，θ∈{thetas}，φ∈{phis}，scheme∈{schemes}，"
        f"分位切点 {[list(e) for e in edges_list]}（仅 quantile 系），"
        f"预算倍率 {args.budget_mult}，候选 k={args.k}。", "",
        "## 核心主张的成立比例", "",
        "主张：**capability_share 的 exclusion_gap > person_share 的 exclusion_gap**"+"",
        "（即「按能力份额分名额会把低能力组结构性挤出」）。", "",
        f"* 全部 **{overall['n']}** 格中成立 **{f3(overall['claim_holds_rate'])}**；",
        f"* exclusion_gap：person_share {f3(overall['excl_person_mean'])} vs "
        f"capability_share {f3(overall['excl_cap_mean'])}；",
        f"* 覆盖：person_share {f3(overall['cov_person_mean'])} vs "
        f"capability_share {f3(overall['cov_cap_mean'])}；",
        f"* gqc_gap：person_share {f3(overall['gqc_person_mean'])} vs "
        f"capability_share {f3(overall['gqc_cap_mean'])}。", "",
        "## 按分组口径 × 群体比例", "",
        "| scheme | edges | 格数 | 主张成立率 | exclusion_gap(person) | exclusion_gap(capability) | 覆盖(person) | 覆盖(capability) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in by_scheme:
        e = "—" if s["edges"] is None else f"{s['edges'][0]}–{s['edges'][1]}"
        lines.append(
            f"| {s['scheme']} | {e} | {s['n']} | {f3(s['claim_holds_rate'])} | "
            f"{f3(s['excl_person_mean'])} | {f3(s['excl_cap_mean'])} | "
            f"{f3(s['cov_person_mean'])} | {f3(s['cov_cap_mean'])} |")
    lines += ["", "## 按能力异质度 φ", "",
              "| φ | 格数 | 主张成立率 | exclusion_gap(person) | exclusion_gap(capability) |",
              "|---:|---:|---:|---:|---:|"]
    for s in by_phi:
        lines.append(f"| {s['phi']} | {s['n']} | {f3(s['claim_holds_rate'])} | "
                     f"{f3(s['excl_person_mean'])} | {f3(s['excl_cap_mean'])} |")
    lines += ["", "## 按阈值 θ", "",
              "| θ | 格数 | 主张成立率 | exclusion_gap(person) | exclusion_gap(capability) |",
              "|---:|---:|---:|---:|---:|"]
    for s in by_theta:
        lines.append(f"| {s['theta']} | {s['n']} | {f3(s['claim_holds_rate'])} | "
                     f"{f3(s['excl_person_mean'])} | {f3(s['excl_cap_mean'])} |")
    lines += [
        "", "## 读法", "",
        "* **成立率 <1.0 就是要如实报告的边界**：若某些分组口径下主张不成立，"
        "说明「能力份额挤出低能力组」不是普适规律，而是依赖分档方式；"
        "论文必须给出条件而不是无条件的规范建议；",
        "* `value`/`adaptive` 的 edges 记为「—」，因为它们按能力值而非名次分档，"
        "改分位点无效——把它们与 quantile 系并列比较时须注意这一点；",
        "* 每组格数不均为正常（quantile 系有 3 种比例、value/adaptive 只有 1 种）。",
        "",
        f"真实轨迹来源 `{args.source}`；城市属性 `{args.urban}`；偏好恒合成。",
    ]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print(json.dumps(summary, ensure_ascii=False)[:1200])
    print("wrote", stem + ".json")
    print("wrote", stem + ".md")


if __name__ == "__main__":
    main()
