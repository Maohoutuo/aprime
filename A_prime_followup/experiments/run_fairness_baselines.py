# -*- coding: utf-8 -*-
"""E-FAIR：公平口径对照（研究路线 §7-D 的 P111/P112/P113/P117）。

    py -3.14 experiments\run_fairness_baselines.py --n 40 --theta 0,0.3,0.6

比较四种「谁该拿名额」的规范：

* **none（A′）**：无配额，纯覆盖（效率上界，公平无保证）；
* **person_share（GQC）**：名额 ∝ 合法池内**人数份额**（一人一票）；
* **capability_share**：名额 ∝ **能力份额**（Σ|F_u| 占比，CFI 型"能者多占"）；
* **least_selected**：每次优先名额/人数比最低的组（Least-Selected 轮转式）。

报告：覆盖率、`gqc_gap`（名额 vs 人数份额）、`cfi_gap`（名额 vs 能力份额）、
`exclusion_gap`（低能力组被排除率 − 高能力组，合法池内）、`jain_selected`、
`jain_feasible`。并逐组公开 **合法人数 / 被选人数 / 名额份额**（P113），
以及**能力并列率、非空组数**（分组是否退化的诊断）。

稳定性（P114）：`--phi` 给多个群体异质度、`--scheme` 给多种分桶方案，
检验"GQC 压 gqc_gap、抬 cfi_gap"这一对是否跨设定稳定。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))

import aprime  # noqa: F401,E402
from aprime import groups as G  # noqa: E402
from aprime.analysis import stats as S  # noqa: E402
from aprime.analysis.fairness import fairness_report  # noqa: E402
from aprime.availability import require_available  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.homogeneity import with_homogeneity  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.provenance import stamp  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from mapus.data.instances import make_mapus_instance  # noqa: E402


def _unit(problem, c) -> float:
    return 1.0 if problem.cfg.budget_kind == "count" else float(c.steps)


def _need_cost(problem, group_of: Dict[str, str], floors: Dict[str, int]) -> float:
    """满足给定下界所需的最低成本：每组取该组内**每人最便宜**路线，按成本取前 floor_g 个求和。"""
    per_group: Dict[str, List[float]] = {}
    for w in problem.eligible_workers():
        g = group_of.get(w)
        if g is None:
            continue
        cheapest = min(_unit(problem, c) for c in problem.by_worker[w]
                       if problem.is_eligible(c))
        per_group.setdefault(g, []).append(cheapest)
    total = 0.0
    for g, need in floors.items():
        if need <= 0:
            continue
        pool = sorted(per_group.get(g, []))
        total += float(sum(pool[:need]))
    return total


def quota_greedy_hard(problem, floors: Dict[str, int], group_of: Dict[str, str],
                      max_k: int = 12):
    """硬下界贪心（划分分组）：每步用"其余组仍能补齐"的闭式检查（命题 1）。"""
    elems = list(problem.eligible)
    used, sel, covered, cost = set(), [], set(), 0.0
    cnt: Dict[str, int] = {g: 0 for g in floors}

    def group_cheapest(g: str, k: int) -> Optional[float]:
        per: Dict[str, float] = {}
        for e in elems:
            if e.wid in used or group_of.get(e.wid) != g:
                continue
            u = _unit(problem, e)
            if e.wid not in per or u < per[e.wid]:
                per[e.wid] = u
        pool = sorted(per.values())
        return None if len(pool) < k else float(sum(pool[:k]))

    def can_complete(slots_left: int) -> bool:
        rem = float(problem.budget) - cost
        total_need = 0
        for g, f in floors.items():
            need = f - cnt.get(g, 0)
            if need <= 0:
                continue
            total_need += need
            sub = group_cheapest(g, need)
            if sub is None:
                return False
            rem -= sub
            if rem < -1e-9:
                return False
        return total_need <= slots_left

    while len(sel) < max_k:
        best, best_key = None, None
        for e in elems:
            if e.wid in used:
                continue
            g = group_of.get(e.wid)
            if g is None or cnt.get(g, 0) + 1 > max_k:
                continue
            u = _unit(problem, e)
            if cost + u > problem.budget + 1e-9:
                continue
            gain = len(e.cells - covered)
            if gain <= 0:
                continue
            cnt[g] = cnt.get(g, 0) + 1
            used.add(e.wid)
            cost += u
            ok = can_complete(max_k - len(sel) - 1)
            cost -= u
            used.discard(e.wid)
            cnt[g] -= 1
            if not ok:
                continue
            key = (gain / u) if u > 0 else float(gain)
            if best is None or key > best_key:
                best, best_key = e, key
        if best is None:
            break
        sel.append(best)
        used.add(best.wid)
        covered |= best.cells
        cost += _unit(problem, best)
        cnt[group_of.get(best.wid)] = cnt.get(group_of.get(best.wid), 0) + 1
    return sel


def least_selected_greedy(problem, group_of: Dict[str, str], max_k: int = 12):
    """Least-Selected：每步在合法候选里优先"被选比例最低"的组，再按边际覆盖。"""
    elems = list(problem.eligible)
    elig_cnt: Dict[str, int] = {}
    for e in elems:
        g = group_of.get(e.wid)
        elig_cnt[g] = elig_cnt.get(g, 0) + 1
    used, sel, covered, cost = set(), [], set(), 0.0
    cnt: Dict[str, int] = {g: 0 for g in elig_cnt}
    while len(sel) < max_k:
        best, best_key = None, None
        for e in elems:
            if e.wid in used:
                continue
            g = group_of.get(e.wid)
            if g is None:
                continue
            u = _unit(problem, e)
            if cost + u > problem.budget + 1e-9:
                continue
            gain = len(e.cells - covered)
            if gain <= 0:
                continue
            ratio = cnt.get(g, 0) / max(1, elig_cnt[g])   # 被选比例越低越优先
            key = (-ratio, gain)                          # 先压被选比例，再增益
            if best is None or key > best_key:
                best, best_key = e, key
        if best is None:
            break
        sel.append(best)
        used.add(best.wid)
        covered |= best.cells
        cost += _unit(problem, best)
        g = group_of.get(best.wid)
        cnt[g] = cnt.get(g, 0) + 1
    return sel


def _group_diag(prob, sel, group_of, scheme) -> dict:
    """P113：逐组合法人数 / 被选人数 / 名额份额 + 并列率 + 非空组数。"""
    caps = {w: sum(1 for c in prob.by_worker[w] if prob.is_eligible(c)) for w in prob.by_worker}
    feasible = [w for w in prob.by_worker if caps[w] >= 1]
    from collections import Counter as _C
    hist = _C(caps[w] for w in feasible)
    tie_rate = (sum(v for v in hist.values() if v > 1) / len(feasible)) if feasible else 0.0
    counts = G.group_counts(sel, group_of)
    elig = {g: 0 for g in set(group_of.values())}
    for w in feasible:
        g = group_of.get(w)
        if g is not None:
            elig[g] = elig.get(g, 0) + 1
    share = G.group_shares(group_of) if group_of else {}
    n_sel = max(1, len(sel))
    per_group = {}
    for g in sorted(elig):
        per_group[g] = {
            "eligible": elig[g],
            "selected": counts.get(g, 0),
            "quota_share": round(share.get(g, 0.0), 4),
            "selected_share": round(counts.get(g, 0) / n_sel, 4),
        }
    return {"scheme": scheme, "n_groups": len(share),
            "tie_rate": round(tie_rate, 4), "per_group": per_group}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="tdrive_small")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--target-k", type=int, default=12)
    ap.add_argument("--budget-mult", type=float, default=1.2,
                    help="预算倍数（相对两套配额所需最低成本），>1 留余量以避免硬配额全空")
    ap.add_argument("--theta", default="0,0.3,0.6")
    ap.add_argument("--phis", default="0", help="群体异质度（with_homogeneity），逗号分隔")
    ap.add_argument("--scheme", default="value", choices=list(G.GROUP_SCHEMES))
    ap.add_argument("--source", default="tdrive")
    ap.add_argument("--urban", choices=["osm", "synthetic"], default="osm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()
    require_available("E1.1")
    thetas = [float(x) for x in args.theta.split(",") if x.strip()]
    phis = [float(x) for x in args.phis.split(",") if x.strip()]

    RULES = ("none", "person_share", "capability_share", "least_selected")
    rows: List[dict] = []
    t0all = time.time()
    for phi in phis:
        for i in range(args.n):
            inst = make_mapus_instance(args.setting, i, source=args.source,
                                       urban_source=args.urban)
            inst = with_homogeneity(inst, phi, seed=i + args.seed)
            cands = build_candidates(inst, k=args.k, seed=args.seed + i)
            for theta in thetas:
                probe = make_problem(inst, cands,
                                     APrimeConfig(theta=theta, k_cand=args.k, budget=1e12))
                group_of = G.capability_groups(probe, scheme=args.scheme)
                if not group_of:
                    continue
                share = G.group_shares(group_of)
                k0 = args.target_k
                # 人数份额下界 vs 能力份额下界
                person_floors = {g: max(0, int(math.floor(s * k0))) for g, s in share.items()}
                caps = {w: sum(1 for c in probe.by_worker[w] if probe.is_eligible(c))
                        for w in probe.by_worker}
                cap_by_group: Dict[str, float] = {}
                for w, g in group_of.items():
                    cap_by_group[g] = cap_by_group.get(g, 0) + caps.get(w, 0)
                tot_cap = sum(cap_by_group.values()) or 1.0
                cap_share = {g: v / tot_cap for g, v in cap_by_group.items()}
                cap_floors = {g: max(0, int(math.floor(cap_share[g] * k0)))
                              for g in cap_share}
                # 把预算标定到"能买下配额"（否则硬配额全空，对照失真）；
                # 取两套配额所需成本的较大者，保证双方都可行、且预算口径一致。
                need = max(_need_cost(probe, group_of, person_floors),
                           _need_cost(probe, group_of, cap_floors), 1.0)
                budget = need * args.budget_mult
                prob = make_problem(inst, cands,
                                    APrimeConfig(theta=theta, k_cand=args.k, budget=budget))

                rec = {"phi": phi, "instance": i, "theta": theta,
                       "n_eligible_workers": len(prob.eligible_workers()),
                       "budget": round(prob.budget, 3), "rules": {}}
                sels = {
                    "none": _greedy_none(prob),
                    "person_share": quota_greedy_hard(prob, person_floors, group_of, k0),
                    "capability_share": quota_greedy_hard(prob, cap_floors, group_of, k0),
                    "least_selected": least_selected_greedy(prob, group_of, k0),
                }
                for rule in RULES:
                    sel = sels[rule]
                    rep = fairness_report(prob, sel, grid=(inst.nx, inst.ny),
                                          covered_cells=prob.covered(sel))
                    rec["rules"][rule] = {
                        "coverage": prob.coverage(sel),
                        "gqc_gap": round(G.gqc_gap(sel, group_of), 4),
                        "cfi_gap": rep["cfi_gap"],
                        "exclusion_gap": rep["exclusion_gap"],
                        "jain_selected": rep["jain_selected"],
                        "jain_feasible": rep["jain_feasible"],
                        "ks_capability": rep["ks_capability"],
                        "rank_shift": rep["rank_shift"],
                        "feasible": prob.feasible(sel),
                    }
                rec["group_diag"] = _group_diag(prob, sels["person_share"], group_of, args.scheme)
                rec["provenance"] = stamp({}, instance=inst).get("provenance")
                rows.append(rec)
            if (i + 1) % 10 == 0:
                print(f"[phi={phi} inst {i+1}/{args.n}] {time.time()-t0all:.0f}s", flush=True)

    summary: Dict[str, dict] = {}
    for rule in RULES:
        def ser(field):
            return [r["rules"][rule][field] for r in rows if rule in r["rules"]]
        summary[rule] = {
            "coverage": S.describe(ser("coverage")),
            "gqc_gap": S.describe(ser("gqc_gap")),
            "cfi_gap": S.describe(ser("cfi_gap")),
            "exclusion_gap": S.describe(ser("exclusion_gap")),
            "jain_feasible": S.describe(ser("jain_feasible")),
        }
    # 关键配对检验：person_share vs capability_share
    pair = {}
    for field in ("gqc_gap", "cfi_gap", "exclusion_gap", "coverage"):
        a = [r["rules"]["person_share"][field] for r in rows]
        b = [r["rules"]["capability_share"][field] for r in rows]
        pair[field] = S.paired_test(a, b)

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, "fairness_baselines")
    payload = {"setting": args.setting, "n": args.n, "phis": phis, "scheme": args.scheme,
               "thetas": thetas, "summary": summary, "person_vs_capability": pair,
               "rows": rows}
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 公平口径对照（研究路线 §7-D P111/P112/P113/P117）", "",
        f"实例 {args.n}，θ∈{thetas}，φ∈{phis}，分桶 `{args.scheme}`，k0={args.target_k}。", "",
        "## 四种规范对照（均值 [95% CI]）", "",
        "| 规则 | 覆盖 | gqc_gap↓ | cfi_gap↓ | exclusion_gap↓ | jain_feasible↑ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for rule in RULES:
        s = summary[rule]

        def cell(d):
            return f"{d['mean']:.3f} [{d['ci95_low']:.3f},{d['ci95_high']:.3f}]"
        lines.append(f"| {rule} | {cell(s['coverage'])} | {cell(s['gqc_gap'])} | "
                     f"{cell(s['cfi_gap'])} | {cell(s['exclusion_gap'])} | "
                     f"{cell(s['jain_feasible'])} |")
    lines += ["", "## person_share vs capability_share 配对检验", "",
              "| 指标 | 均值差 | p | Cohen's d_z | Cliff's δ | 效应档位 |",
              "|---|---:|---:|---:|---:|---|"]
    for field, t in pair.items():
        if "p_value" in t:
            lines.append(f"| {field} | {t['mean_diff']:.4f} | {t['p_value']:.4g} | "
                         f"{t['dz']:.3f} | {t['cliffs_delta']:.3f} | "
                         f"{S.effect_label(t['cliffs_delta'])} |")
    # 分组诊断（取第一个格子示意 + 跨格并列率均值）
    tie_rates = [r["group_diag"]["tie_rate"] for r in rows if r.get("group_diag")]
    neg = [r["group_diag"]["n_groups"] for r in rows if r.get("group_diag")]
    if tie_rates:
        lines += ["", "## 分组诊断（P113）", "",
                  f"跨格平均能力并列率 **{sum(tie_rates)/len(tie_rates):.3f}**，"
                  f"平均非空组数 **{sum(neg)/len(neg):.2f}**。逐格明细见 json 的 `group_diag`。", ""]
        ex = rows[0]["group_diag"]["per_group"] if rows and rows[0].get("group_diag") else {}
        if ex:
            lines += ["示例首格逐组（合法人数 / 被选人数 / 名额份额 / 被选份额）：", "",
                      "| 组 | 合法 | 被选 | 名额份额 | 被选份额 |", "|---|---:|---:|---:|---:|"]
            for g, d in ex.items():
                lines.append(f"| {g} | {d['eligible']} | {d['selected']} | "
                             f"{d['quota_share']:.3f} | {d['selected_share']:.3f} |")
    lines += ["", "## 读法", "",
              "* **两个公平观互相冲突**：person_share 压低 `gqc_gap`、抬高 `cfi_gap`；"
              "capability_share 反之——这正是创新点 3 的论点（§groups 文档已声明）；",
              "* `exclusion_gap` 衡量低能力者是否被结构性挤出，才是真正该看的公平方向；",
              "* 所有指标只在**合法池**内计算，`feasible_rate` 的代价单独由 P1/P5 报告。"]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(json.dumps({k: v["gqc_gap"]["mean"] for k, v in summary.items()}, ensure_ascii=False)[:600])
    print("wrote", stem + ".json")
    print("wrote", stem + ".md")


def _greedy_none(prob):
    """无配额覆盖贪心（与 A′ 同构、但不做配额），用作公平对照基线的"效率上界"。"""
    from aprime.solvers.greedy import solve

    return solve(prob, with_ls=False)[0]


if __name__ == "__main__":
    main()
