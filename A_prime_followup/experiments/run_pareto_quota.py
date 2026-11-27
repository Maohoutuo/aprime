# -*- coding: utf-8 -*-
"""P2：公平（配额偏差）—覆盖—可行率 Pareto（真实 T-Drive）。

    py -3.14 experiments\run_pareto_quota.py --n 8 --theta 0,0.45,0.9

三种方法在同一实例、同一 θ、同一预算上比较：

* **A′**：无配额贪心（效率上界，公平无保证）；
* **GQC**：比例下界的软配额（`kappa` 控制松紧，预算不够时自动降 κ）；
* **QG（quota-greedy）**：把"κ·人数份额"当**硬**下界，逐步贪婪但每步用
  划分结构的闭式可行性（命题 1）检查"补得齐下界"，因此只要实例可行就不会违约。

每个格子记录覆盖率、`gqc_gap`（名额份额的 L1 偏差）、硬下界是否满足、以及
**该配额本身是否可行**（`diagnose` 精确判定）。这样"方法失败"与"配额定义买不起"
可以分开看。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))

import aprime  # noqa: F401,E402
from aprime import groups as G  # noqa: E402
from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.availability import require_available  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.provenance import stamp  # noqa: E402
from aprime.quota import QuotaSpec, eligible_cost_map, groups_of  # noqa: E402
from aprime.solvers import gqc as GQC  # noqa: E402
from aprime.solvers.greedy import solve  # noqa: E402
from mapus.data.instances import make_mapus_instance  # noqa: E402


def _unit(problem, c) -> float:
    return 1.0 if problem.cfg.budget_kind == "count" else float(c.steps)


def quota_greedy(problem, spec: QuotaSpec, group_of: Dict[str, str],
                 max_k: int = 12):
    """硬下界贪心（划分分组）。每步模拟加入后检查"下界仍补得齐"，补不齐就不选。"""
    elems = list(problem.eligible)
    floors = {g: spec.lower_of(g) for g in spec.groups}
    used: set = set()
    sel: List = []
    covered: set = set()
    cost = 0.0
    cnt: Dict[str, int] = {g: 0 for g in floors}

    def group_cheapest(g: str, k: int) -> Optional[float]:
        """组内剩余参与者的**每人最便宜**路线之和（每人只能计一次，否则会低估）。"""
        per: Dict[str, float] = {}
        for e in elems:
            if e.wid in used or group_of.get(e.wid) != g:
                continue
            u = _unit(problem, e)
            if e.wid not in per or u < per[e.wid]:
                per[e.wid] = u
        pool = sorted(per.values())
        if len(pool) < k:
            return None
        return float(sum(pool[:k]))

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
        # 名额槽位也必须够：高增益选择不能把"补下界"的坑位挤掉
        return total_need <= slots_left

    require_gain = True
    while len(sel) < max_k:
        best, best_key = None, None
        for e in elems:
            if e.wid in used:
                continue
            g = group_of.get(e.wid)
            if g is None:
                continue
            if cnt.get(g, 0) + 1 > spec.upper_of(g):
                continue
            u = _unit(problem, e)
            if cost + u > problem.budget + 1e-9:
                continue
            gain = len(e.cells - covered)
            if require_gain and gain <= 0:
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
            if require_gain:
                require_gain = False
                continue
            break
        sel.append(best)
        used.add(best.wid)
        covered |= best.cells
        cost += _unit(problem, best)
        g = group_of.get(best.wid)
        cnt[g] = cnt.get(g, 0) + 1
    info = {"coverage": problem.coverage(sel),
            "floor_ok": all(cnt.get(g, 0) >= f for g, f in floors.items()),
            "counts": cnt, "cost": round(cost, 4)}
    return sel, info


def hard_floors(problem, group_of: Dict[str, str], k0: int, kappa: float) -> Dict[str, int]:
    share = G.group_shares(group_of)
    return {g: max(0, int(math.floor(kappa * s * k0))) for g, s in share.items()}


def need_cost(problem, group_of: Dict[str, str], floors: Dict[str, int]) -> float:
    costs = eligible_cost_map(problem)
    total = 0.0
    for g, need in floors.items():
        if need <= 0:
            continue
        pool = sorted(costs[w] for w in costs if group_of.get(w) == g)
        total += float(sum(pool[:need]))
    return total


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
    ap.add_argument("--no-ls", action="store_true", default=True,
                    help="网格实验默认关闭 A′ 的局部搜索以保证可重复的时长")
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()
    require_available("E1.1")
    thetas = [float(x) for x in args.theta.split(",") if x.strip()]
    kappas = [float(x) for x in args.kappas.split(",") if x.strip()]
    tiers = [float(x) for x in args.tiers.split(",") if x.strip()]

    rows: List[dict] = []
    for i in range(args.n):
        inst = make_mapus_instance(args.setting, i, source=args.source,
                                   urban_source=args.urban)
        cands = build_candidates(inst, k=args.k, seed=211 + i)
        for theta in thetas:
            base = make_problem(inst, cands,
                                APrimeConfig(theta=theta, k_cand=args.k,
                                             budget=1e12, budget_kind="steps"))
            group_of = G.capability_groups(base, scheme="value")
            floors_full = hard_floors(base, group_of, args.target_k, 1.0)
            need = need_cost(base, group_of, floors_full)
            default_budget = make_problem(
                inst, cands, APrimeConfig(theta=theta, k_cand=args.k)).budget
            for tier in tiers:
                budget = need * tier if need > 0 else default_budget
                prob = make_problem(inst, cands,
                                    APrimeConfig(theta=theta, k_cand=args.k,
                                                 budget=budget, budget_kind="steps"))
                for kappa in kappas:
                    floors = hard_floors(prob, group_of, args.target_k, kappa)
                    spec = QuotaSpec(lower=floors)
                    spec_check = D.diagnose(prob, spec, group_of, explain=False)
                    spec_feasible = spec_check.feasible
                    # A′
                    t0 = time.perf_counter()
                    sel_a, _ = solve(prob, with_ls=False)
                    a_gap = G.gqc_gap(sel_a, group_of)
                    a = {"coverage": prob.coverage(sel_a), "gap": a_gap,
                         "seconds": time.perf_counter() - t0}
                    # GQC
                    t0 = time.perf_counter()
                    params = GQC.GQCParams(kappa=kappa, target_k=args.target_k,
                                           min_rep=0)
                    sel_g, info_g = GQC.gqc_greedy(prob, params)
                    g = {"coverage": info_g["coverage"], "gap": info_g["gqc_gap"],
                         "floor_ok": info_g["floor_ok"],
                         "kappa_eff": info_g.get("kappa_eff"),
                         "seconds": time.perf_counter() - t0}
                    # QG（硬下界；若配额本身不可行，先按最小下界削减松弛，再求解）
                    t0 = time.perf_counter()
                    diag = D.diagnose(prob, spec, group_of, explain=False)
                    spec_feasible = diag.feasible
                    spec_used = spec
                    relaxed = 0
                    if not diag.feasible:
                        rel = D.minimum_relaxation(prob, spec, group_of)
                        red = (rel.get("quota") or {}).get("reduction_by_group") or {}
                        if not red:
                            # 枚举规模过大时 minimum_relaxation 会拒绝作答，改用 MILP 后端
                            from aprime.analysis import feasibility_ilp as F

                            red = (F.min_quota_relaxation(prob, spec, group_of)
                                   .get("reduction_by_group") or {})
                        if red:
                            spec_used = QuotaSpec(
                                lower={g: max(0, spec.lower_of(g) - int(red.get(g, 0)))
                                       for g in spec.groups})
                            relaxed = int(sum(red.values()))
                    sel_q, info_q = quota_greedy(prob, spec_used, group_of,
                                                 max_k=args.target_k)
                    q = {"coverage": info_q["coverage"],
                         "gap": G.gqc_gap(sel_q, group_of),
                         "floor_ok": info_q["floor_ok"],
                         "floor_ok_original": bool(info_q["floor_ok"]) if spec_feasible else None,
                         "relaxed": relaxed,
                         "seconds": time.perf_counter() - t0}
                    rows.append({
                        "instance": i, "theta": theta, "kappa": kappa, "tier": tier,
                        "budget": round(budget, 3), "need": round(need, 3),
                        "spec_feasible": spec_feasible,
                        "qg_relaxed": relaxed,
                        "n_eligible": len(prob.eligible),
                        "A_prime": a, "GQC": g, "QG": q,
                        "provenance": stamp({}, instance=inst).get("provenance"),
                    })

    # ---------------- 汇总 ----------------
    def agg(key, field):
        vals = [r[key][field] for r in rows if r[key].get(field) is not None]
        return sum(vals) / len(vals) if vals else None

    summary = []
    for theta in thetas:
        for kappa in kappas:
            part = [r for r in rows if r["theta"] == theta and r["kappa"] == kappa]
            if not part:
                continue
            summary.append({
                "theta": theta, "kappa": kappa, "n": len(part),
                "feasible_rate": sum(r["spec_feasible"] for r in part) / len(part),
                "coverage_A": sum(r["A_prime"]["coverage"] for r in part) / len(part),
                "coverage_GQC": sum(r["GQC"]["coverage"] for r in part) / len(part),
                "coverage_QG": sum(r["QG"]["coverage"] for r in part) / len(part),
                "gap_A": sum(r["A_prime"]["gap"] for r in part) / len(part),
                "gap_GQC": sum(r["GQC"]["gap"] for r in part) / len(part),
                "gap_QG": sum(r["QG"]["gap"] for r in part) / len(part),
                "floor_ok_GQC": sum(bool(r["GQC"]["floor_ok"]) for r in part) / len(part),
                "floor_ok_QG": sum(bool(r["QG"]["floor_ok"]) for r in part) / len(part),
                "floor_ok_QG_original": sum(
                    1 for r in part
                    if r["qg_relaxed"] == 0 and bool(r["QG"]["floor_ok"])) / len(part),
                "relaxed_QG": sum(int(r.get("qg_relaxed", 0)) for r in part) / len(part),
                # 只有配额本身可行的格子才有资格谈"算法是否兑现承诺"
                "n_spec_feasible": sum(r["spec_feasible"] for r in part),
                "floor_ok_QG_on_feasible": (
                    sum(1 for r in part if r["spec_feasible"] and bool(r["QG"]["floor_ok"]))
                    / max(1, sum(r["spec_feasible"] for r in part))),
            })

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, "pareto_quota_tdrive")
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"rows": rows, "summary": summary}, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 真实 T-Drive：公平—覆盖—可行率 Pareto（P2）", "",
        f"实例 {args.n}，θ∈{thetas}，κ∈{kappas}，预算档位 {tiers}（相对满足 κ=1 下界的最低成本）。", "",
        "方法：**A′**（无配额）、**GQC**（软比例配额）、**QG**（硬比例下界 + 闭式可行性检查）。", "",
        "| θ | κ | 配额可行率 | 覆盖 A′ | 覆盖 GQC | 覆盖 QG | 偏差 A′ | 偏差 GQC | 偏差 QG | floor OK（GQC/QG，松弛后） | QG 原规格兑现率 | QG 平均削减 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        lines.append(
            f"| {s['theta']:.2f} | {s['kappa']:.2f} | {s['feasible_rate']:.2f} | "
            f"{s['coverage_A']:.2f} | {s['coverage_GQC']:.2f} | {s['coverage_QG']:.2f} | "
            f"{s['gap_A']:.3f} | {s['gap_GQC']:.3f} | {s['gap_QG']:.3f} | "
            f"{s['floor_ok_GQC']:.2f}/{s['floor_ok_QG']:.2f} | "
            f"{s['floor_ok_QG_original']:.2f} | {s['relaxed_QG']:.2f} |")
    lines += ["", "读法：偏差是名额份额的 L1 距离（越小越公平），覆盖是被覆盖单元数（越大越高效）。"
              "A′ 应落在「高覆盖、高偏差」一端；QG 与 GQC 应沿 Pareto 前沿向「低偏差」移动，"
              "而 QG 在可行实例上不应出现 floor 违约。"]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(thetas), figsize=(4.2 * len(thetas), 3.6),
                                 squeeze=False)
        colors = {"A_prime": "tab:gray", "GQC": "tab:blue", "QG": "tab:orange"}
        for ax, theta in zip(axes[0], thetas):
            part = [r for r in rows if r["theta"] == theta]
            for key, label in (("A_prime", "A′"), ("GQC", "GQC"), ("QG", "QG")):
                ax.scatter([r[key]["gap"] for r in part],
                           [r[key]["coverage"] for r in part],
                           s=14, alpha=0.65, label=label, c=colors[key])
            ax.set_title(f"θ={theta:.2f}")
            ax.set_xlabel("quota gap (L1)")
            ax.set_ylabel("coverage")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3)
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
