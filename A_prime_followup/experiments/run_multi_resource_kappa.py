# -*- coding: utf-8 -*-
r"""多资源预算下的 $\kappa_{\mathrm{eff}}$（实验方向 B）。

    py -3.14 A_prime_followup\experiments\run_multi_resource_kappa.py
    py -3.14 A_prime_followup\experiments\run_multi_resource_kappa.py --resources 4 --tier 0.6,1.0,1.4

核心问题：当前 $\kappa_{\mathrm{eff}}$ 只在**单预算**下定义（命题 1 闭式判定）。
真实空间众包常有多维资源（不同城区、不同时间段、不同技能各自有上限），
把多维资源折成单一总预算会高估可行性（P107 实测误判 11.1%）。

本实验在**划分结构 + 多资源预算**下，对每组比例下界 $\kappa$（所有组同比例，
$\text{下界}_g = \lfloor \kappa \cdot s_g \cdot k_0 \rfloor$），用 `diagnose()`（MILP 精确判定）
二分求最大可承受的 $\kappa_{\mathrm{eff}}$，再与"把各资源容量折成单一总预算"
的单资源 $\kappa_{\mathrm{eff}}$ 对照。

输出：
* 每个资源档位 × θ 的多资源 $\kappa_{\mathrm{eff}}$（精确）；
* 等额单资源折算值；两者之差（折损）；
* 各资源的最低消耗基准（`screen()` 资源筛查给出），供口径复现。

口径：划分分组（`scheme=value`），偏好合成，参与者 T-Drive 真实轨迹，
城市属性合成。结果：`A_prime_followup/results/multi_resource_kappa.{json,md}`
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))

from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.dense import make_dense_instance  # noqa: E402
from aprime.groups import capability_groups, group_shares  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.quota import (MultiResourceBudget, QuotaSpec,  # noqa: E402
                          proportional_floors, screen)

OUT_JSON = os.path.join(HERE, "..", "results", "multi_resource_kappa.json")
OUT_MD = os.path.join(HERE, "..", "results", "multi_resource_kappa.md")

DATASET = "tdrive"
SCALE = "small"
N_WORKERS = 24
THETAS = (0.3, 0.6)
INSTANCES = (0, 1, 2)
K = 12
GRID = 32


def _resource_of_cell(cell: Tuple[int, int], n_resources: int) -> str:
    x, y = cell
    return f"r{x % n_resources}"


def _build_inst_cands(theta: float, idx: int):
    inst = make_dense_instance(dataset=DATASET, scale=SCALE, n_workers=N_WORKERS,
                               source="tdrive", index=idx)
    cands = build_candidates(inst, k=K, seed=2000 + idx)
    return inst, cands


def _build_problem(inst, cands, theta: float, budget: float,
                   budget_kind: str = "steps"):
    return make_problem(inst, cands, APrimeConfig(theta=theta, k_cand=K,
                                                  budget=float(budget),
                                                  budget_kind=budget_kind))


def _floors_for(problem, group_of: Dict[str, str], kappa: float,
                k0: int = K) -> Dict[str, int]:
    share = dict(group_shares(group_of))
    return proportional_floors(share, k0, kappa)


def _resource_budget(inst, problem, n_resources: int,
                     tier: float) -> MultiResourceBudget:
    """基准容量：先跑一次 κ=1 的多资源 screen，取各资源最低消耗作为基准，× tier。"""
    group_of = capability_groups(problem, scheme="value")
    floors = _floors_for(problem, group_of, 1.0)
    spec1 = QuotaSpec(lower=floors)
    region = {c: _resource_of_cell(c, n_resources) for c in
              {(x, y) for x in range(GRID) for y in range(GRID)}}
    mb = MultiResourceBudget(caps={f"r{i}": 1.0 for i in range(n_resources)},
                             region_of_cell=region, n_resources=n_resources)
    scr = screen(problem, spec1, group_of)
    base = dict(scr.resource_need) if scr.resource_need else {
        f"r{i}": 1.0 for i in range(n_resources)}
    # 基准容量 = 各资源满足 κ=1 下界所需最低消耗；tier 缩放制造压力
    caps = {r: max(1.0, v * tier) for r, v in base.items()}
    return MultiResourceBudget(caps=caps, region_of_cell=region,
                               n_resources=n_resources)


def _diagnose_feasible(problem, group_of, floors,
                       mbudget: Optional[MultiResourceBudget]) -> bool:
    spec = QuotaSpec(lower=floors, mbudget=mbudget)
    res = D.diagnose(problem, spec, group_of, explain=False)
    return bool(res.feasible)


def _bisect_kappa(problem, group_of, mbudget, lo: float, hi: float,
                  k0: int = K) -> float:
    """可行性对 κ 单调（下界随 κ 非减），二分最大可行 κ。"""
    for _ in range(40):
        mid = (lo + hi) / 2
        floors = _floors_for(problem, group_of, mid, k0)
        if _diagnose_feasible(problem, group_of, floors, mbudget):
            lo = mid
        else:
            hi = mid
    return lo


def _single_resource_kappa_eff(problem, group_of, total_capacity: float,
                               k0: int = K) -> float:
    """等价单资源：把各资源容量折成一个总容量，用同一 MILP 诊断口径。

    与多资源版唯一的区别是容量结构（独立 vs 合并），故 gap 纯粹反映
    资源耦合带来的可行性损失，不受量纲或算法口径干扰。
    """
    region = {c: "total" for c in
              {(x, y) for x in range(GRID) for y in range(GRID)}}
    mb = MultiResourceBudget(caps={"total": float(total_capacity)},
                             region_of_cell=region, n_resources=1)
    return _bisect_kappa(problem, group_of, mb, 0.0, 1.0, k0)


def run_one(theta: float, idx: int, n_resources: int, tier: float) -> dict:
    inst, cands = _build_inst_cands(theta, idx)
    problem = _build_problem(inst, cands, theta, 1e12)
    group_of = capability_groups(problem, scheme="value")

    # 基准资源容量（κ=1 下界所需最低消耗）× tier
    mbudget = _resource_budget(inst, problem, n_resources, tier)
    total_capacity = float(sum(mbudget.caps.values()))

    # 多资源精确 κ_eff（MILP 诊断）
    kappa_multi = _bisect_kappa(problem, group_of, mbudget, 0.0, 1.0)

    # 等额单资源折算 κ_eff
    kappa_single = _single_resource_kappa_eff(problem, group_of,
                                              total_capacity)

    floors1 = _floors_for(problem, group_of, 1.0)
    feas_k1_multi = _diagnose_feasible(problem, group_of, floors1, mbudget)

    return {
        "theta": theta, "instance": idx, "n_resources": n_resources, "tier": tier,
        "n_eligible": len(problem.eligible),
        "total_capacity": round(total_capacity, 2),
        "caps": {r: round(v, 3) for r, v in mbudget.caps.items()},
        "kappa_multi": round(kappa_multi, 4),
        "kappa_single_folded": round(kappa_single, 4),
        "folding_gap": round(kappa_single - kappa_multi, 4),
        "feasible_kappa1_multi": bool(feas_k1_multi),
        "provenance": "tdrive real trajectories + synthetic preferences, scheme=value",
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--resources", default="2,4,8")
    ap.add_argument("--tier", default="0.6,1.0,1.4")
    ap.add_argument("--instances", type=int, default=3)
    args = ap.parse_args()
    n_resources_list = [int(x) for x in args.resources.split(",") if x.strip()]
    tiers = [float(x) for x in args.tier.split(",") if x.strip()]
    instances = tuple(range(args.instances))

    rows: List[dict] = []
    for nr in n_resources_list:
        for tier in tiers:
            for theta in THETAS:
                for idx in instances:
                    try:
                        r = run_one(theta, idx, nr, tier)
                        rows.append(r)
                        print("done R=%d tier=%.1f theta=%.2f idx=%d "
                              "kappa_multi=%.4f kappa_single=%.4f gap=%.4f" % (
                                  nr, tier, theta, idx, r["kappa_multi"],
                                  r["kappa_single_folded"], r["folding_gap"]))
                    except Exception as exc:  # noqa: BLE001
                        rows.append({"n_resources": nr, "tier": tier,
                                     "theta": theta, "instance": idx,
                                     "error": repr(exc)})
                    sys.stdout.flush()

    # 按 (R, tier, theta) 汇总
    summary = []
    for nr in n_resources_list:
        for tier in tiers:
            for theta in THETAS:
                part = [r for r in rows
                        if r.get("n_resources") == nr and r.get("tier") == tier
                        and r.get("theta") == theta and "error" not in r]
                if not part:
                    continue
                summary.append({
                    "n_resources": nr, "tier": tier, "theta": theta, "n": len(part),
                    "kappa_multi_mean": round(
                        sum(r["kappa_multi"] for r in part) / len(part), 4),
                    "kappa_single_mean": round(
                        sum(r["kappa_single_folded"] for r in part) / len(part), 4),
                    "folding_gap_mean": round(
                        sum(r["folding_gap"] for r in part) / len(part), 4),
                    "feasible_kappa1_rate": sum(
                        1 for r in part if r["feasible_kappa1_multi"]) / len(part),
                })

    payload = {
        "provenance": {
            "kind": "multi-resource kappa_eff experiment",
            "dataset": DATASET, "scale": SCALE, "n_workers": N_WORKERS,
            "preferences": "synthetic", "urban": "synthetic",
            "note": "多资源精确 κ_eff (diagnose/MILP) vs 折成单一总预算的单资源 κ_eff (closed_form)",
        },
        "config": {"thetas": list(THETAS), "instances": list(instances),
                   "tiers": tiers, "n_resources": n_resources_list, "k": K},
        "summary": summary,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 多资源预算下的 $\\kappa_{\\mathrm{eff}}$（实验方向 B）", "",
        "对比两种口径：(1) 多资源精确 $\\kappa_{\\mathrm{eff}}$（`diagnose()` MILP 判定，"
        "各资源独立容量）；(2) 把各资源容量折成单一总预算后的单资源 $\\kappa_{\\mathrm{eff}}$"
        "（`closed_form_feasible` 闭式判定）。折损 = 单资源值 − 多资源值，越大越说明"
        "折预算高估了可行性。", "",
        "| 资源数 | 档位 | θ | 格数 | 多资源 κ_eff | 单资源折算 κ_eff | 折损 | κ=1 可行率 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        lines.append("| %d | %.1f | %.2f | %d | %.4f | %.4f | %.4f | %.2f |" % (
            s["n_resources"], s["tier"], s["theta"], s["n"],
            s["kappa_multi_mean"], s["kappa_single_mean"],
            s["folding_gap_mean"], s["feasible_kappa1_rate"]))
    lines += [
        "", "## 读法", "",
        "* 折损 > 0 说明把多资源折成单一总预算会**高估**可承受的比例下界：单资源口径允许的 κ，"
        "在多资源独立容量下可能不可行（资源耦合瓶颈）。",
        "* tier=1.0 时各资源容量 = 满足 κ=1 下界所需最低消耗；此时若多资源 κ_eff < 1，"
        "说明单独看每个资源都够，但联合约束下仍不可行。",
        "* 资源数越多，折损预期越大（更多独立瓶颈）。",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
