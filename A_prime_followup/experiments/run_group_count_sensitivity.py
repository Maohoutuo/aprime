# -*- coding: utf-8 -*-
"""群体数轴：分组档数 2 / 3 / 4 下公平结论是否稳定（研究路线 §7-D 剩余项）。

    py -3.14 experiments\run_group_count_sensitivity.py --n 8 --n-groups 2,3,4

§7-D 此前只做了「群体比例 / 分组口径 / 能力异质度」三轴，**群体数**一直固定为 3 档
（tight / two / ample）。本脚本补上这一轴：把能力分层改成 2 档、3 档、4 档，
逐格重算两套配额规范的结果，回答：

1. **公平结论是否随群体数翻转**——把能力分成更粗或更细的层，结论会变吗；
2. **多档是否退化**——4 档时是否出现空组（能力无分化），此时 `gqc_gap` 是否还可判读；
3. **主结论的稳健形式**——用"人数份额在覆盖与 gqc_gap 上同时不劣于能力份额"
   这个可操作的表述来度量，而不是只看单一指标方向。

口径要点（必须与结果一起报）：

* ``scheme="value"`` 由 ``|F_u|`` 的取值天然分 3 档，**不支持其它档数**，故本实验固定用
  ``quantile`` / ``quantile_tied``（会显式报错而非悄悄退化）；
* ``exclusion_gap`` 的定义是**按能力中位数二分**后的低/高半区被排除率之差，
  它**不随 ``n_groups`` 改变定义**——组数只通过"配额如何改变选择"间接影响它。
  因此本实验把 ``gqc_gap``（真正依赖分组）与 ``exclusion_gap``（定义不依赖分组）
  **分开解读**，不把后者当作群体数敏感性指标。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from typing import Dict, List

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

# 复用公平基线脚本的选择器与成本标定，避免"两套实现口径不一致"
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
    ap.add_argument("--n-groups", default="2,3,4")
    ap.add_argument("--schemes", default="quantile,quantile_tied",
                    help="value 只支持 3 档，故默认不含 value")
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
    n_groups_list = [int(x) for x in args.n_groups.split(",") if x.strip()]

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
                    for n_groups in n_groups_list:
                        group_of = G.capability_groups(
                            probe, scheme=scheme, n_groups=n_groups)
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
                        prob = make_problem(
                            inst, cands,
                            APrimeConfig(theta=theta, k_cand=args.k,
                                         budget=need * args.budget_mult))

                        sel_p = _rfb.quota_greedy_hard(prob, person_floors, group_of, k0)
                        sel_c = _rfb.quota_greedy_hard(prob, cap_floors, group_of, k0)
                        rep_p = fairness_report(prob, sel_p,
                                                grid=(inst.nx, inst.ny),
                                                covered_cells=prob.covered(sel_p))
                        rep_c = fairness_report(prob, sel_c,
                                                grid=(inst.nx, inst.ny),
                                                covered_cells=prob.covered(sel_c))
                        sizes = {g: sum(1 for v in group_of.values() if v == g)
                                 for g in G.group_order(group_of)}
                        rows.append({
                            "phi": phi, "instance": i, "theta": theta,
                            "scheme": scheme, "n_groups": n_groups,
                            "group_labels": list(G.group_order(group_of)),
                            "group_sizes": sizes,
                            "n_nonempty_groups": sum(1 for v in sizes.values() if v > 0),
                            "budget": round(prob.budget, 3),
                            "person_share": {
                                "coverage": prob.coverage(sel_p),
                                "gqc_gap": round(G.gqc_gap(sel_p, group_of), 4),
                                "cfi_gap": rep_p["cfi_gap"],
                                "exclusion_gap": rep_p["exclusion_gap"],
                            },
                            "capability_share": {
                                "coverage": prob.coverage(sel_c),
                                "gqc_gap": round(G.gqc_gap(sel_c, group_of), 4),
                                "cfi_gap": rep_c["cfi_gap"],
                                "exclusion_gap": rep_c["exclusion_gap"],
                            },
                            "provenance": stamp({}, instance=inst).get("provenance"),
                        })

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None

    def summarize(part):
        """三条判据在给定格集合上的成立率。"""
        dom_cov = [r for r in part
                   if r["person_share"]["coverage"] >= r["capability_share"]["coverage"]]
        dom_gqc = [r for r in part
                   if r["person_share"]["gqc_gap"] <= r["capability_share"]["gqc_gap"]]
        dom_both = [r for r in part
                    if r["person_share"]["coverage"] >= r["capability_share"]["coverage"]
                    and r["person_share"]["gqc_gap"] <= r["capability_share"]["gqc_gap"]]
        excl_higher = [r for r in part
                       if r["capability_share"]["exclusion_gap"]
                       > r["person_share"]["exclusion_gap"]]
        n = len(part)
        return {
            "n": n,
            "cov_dominance_rate": len(dom_cov) / n if n else None,
            "gqc_dominance_rate": len(dom_gqc) / n if n else None,
            "both_dominance_rate": len(dom_both) / n if n else None,
            "excl_claim_rate": len(excl_higher) / n if n else None,
            "coverage_person": mean([r["person_share"]["coverage"] for r in part]),
            "coverage_cap": mean([r["capability_share"]["coverage"] for r in part]),
            "gqc_person": mean([r["person_share"]["gqc_gap"] for r in part]),
            "gqc_cap": mean([r["capability_share"]["gqc_gap"] for r in part]),
            "excl_person": mean([r["person_share"]["exclusion_gap"] for r in part]),
            "excl_cap": mean([r["capability_share"]["exclusion_gap"] for r in part]),
            "nonempty_groups_mean": mean([r["n_nonempty_groups"] for r in part]),
        }

    overall = summarize(rows)
    by_n = []
    for ng in n_groups_list:
        s = summarize([r for r in rows if r["n_groups"] == ng])
        s["n_groups"] = ng
        by_n.append(s)
    by_combo = []
    for ng in n_groups_list:
        for scheme in schemes:
            s = summarize([r for r in rows
                           if r["n_groups"] == ng and r["scheme"] == scheme])
            s["n_groups"] = ng
            s["scheme"] = scheme
            by_combo.append(s)

    summary = {"overall": overall, "by_n_groups": by_n,
               "by_combo": by_combo, "n_cells": len(rows)}

    os.makedirs(args.out_dir, exist_ok=True)
    stem_name = ("group_count_sensitivity_tdrive" if args.source == "tdrive"
                 else f"group_count_sensitivity_{args.source}")
    stem = os.path.join(args.out_dir, stem_name)
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, ensure_ascii=False, indent=2)

    def f3(v):
        return "—" if v is None else f"{v:.3f}"

    lines = [
        f"# 群体数轴：分组档数 2 / 3 / 4（source=`{args.source}`）", "",
        f"实例 {args.n}，θ∈{thetas}，φ∈{phis}，scheme∈{schemes}，"
        f"群体数∈{n_groups_list}，预算倍率 {args.budget_mult}，候选 k={args.k}。", "",
        "## 三条判据的定义", "",
        "* **覆盖不劣**：人数份额的覆盖 ≥ 能力份额的覆盖；",
        "* **名额偏差不劣**：人数份额的 `gqc_gap` ≤ 能力份额的 `gqc_gap`"
        "（`gqc_gap` 真正依赖分组，是群体数轴上的主指标）；",
        "* **双重占优**：上面两条同时成立（本实验的可操作主结论）；",
        "* **排除差方向**：能力份额的 `exclusion_gap` > 人数份额的 `exclusion_gap`。"
        "**注意**：`exclusion_gap` 按能力中位数二分定义，**不随 `n_groups` 改变定义**，"
        "组数只通过「配额如何改变选择」间接影响它，故不能当作群体数敏感性指标。", "",
        "## 按群体数", "",
        "| 群体数 | 格数 | 覆盖不劣 | 名额偏差不劣 | 双重占优 | 排除差方向 | "
        "覆盖(人数/能力) | gqc_gap(人数/能力) | 平均非空组数 |",
        "|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for s in by_n:
        lines.append(
            f"| {s['n_groups']} | {s['n']} | {f3(s['cov_dominance_rate'])} | "
            f"{f3(s['gqc_dominance_rate'])} | {f3(s['both_dominance_rate'])} | "
            f"{f3(s['excl_claim_rate'])} | "
            f"{f3(s['coverage_person'])} / {f3(s['coverage_cap'])} | "
            f"{f3(s['gqc_person'])} / {f3(s['gqc_cap'])} | "
            f"{f3(s['nonempty_groups_mean'])} |")
    lines += ["", "## 群体数 × 分组口径", "",
              "| 群体数 | scheme | 格数 | 覆盖不劣 | 名额偏差不劣 | 双重占优 | 平均非空组数 |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    for s in by_combo:
        lines.append(
            f"| {s['n_groups']} | {s['scheme']} | {s['n']} | "
            f"{f3(s['cov_dominance_rate'])} | {f3(s['gqc_dominance_rate'])} | "
            f"{f3(s['both_dominance_rate'])} | {f3(s['nonempty_groups_mean'])} |")
    lines += [
        "", "## 读法", "",
        "* **群体数越细，越可能出现空组**：看「平均非空组数」是否低于档数。"
        "空组意味着该格能力无分化，`gqc_gap` 在该格不可判读，必须单独标注而不能当有效结果；",
        "* **双重占优率是主结论**：若它在 2/3/4 档下都接近 1，则"
        "\"按人数份额分名额\"相对\"按能力份额\"的优势不依赖群体数；若随档数变化，"
        "则论文只能给出带档数条件的陈述；",
        "* **`exclusion_gap` 一栏只作参照**：它的定义与档数无关，"
        "其数值变化只反映\"配额改变了谁被选中\"，不能读成\"群体数影响公平\"。",
        "",
        f"真实轨迹来源 `{args.source}`；城市属性 `{args.urban}`；偏好恒合成。",
    ]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print(json.dumps(summary, ensure_ascii=False)[:1400])
    print("wrote", stem + ".json")
    print("wrote", stem + ".md")


if __name__ == "__main__":
    main()
