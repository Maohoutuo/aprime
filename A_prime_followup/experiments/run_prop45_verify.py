# -*- coding: utf-8 -*-
"""P3 核验：命题 4（两阶段贪心的完备性）与命题 5（κ_eff 的精确性与单调性）。

    py -3.14 experiments\run_prop45_verify.py --n 10

两部分：

A. **真实 T-Drive**：对不同预算档位计算 κ_eff（`aprime.quota.max_feasible_kappa`），
   验证 (i) κ_eff 处闭式判定为可行；(ii) 相邻网格点闭式判定为不可行（κ_eff<1 时）；
   (iii) 闭式判定与 MILP（`feasibility_ilp.feasible`）在真实实例上逐例一致。

B. **随机小实例**：用枚举算"满足下界的覆盖最优值 OPT_L"，与两阶段贪心（P2 的
   `quota_greedy`）比较，验证命题 4 的完备性——可行实例上 QG 的硬下界必然满足；
   同时报告 QG/OPT_L 覆盖比例的分布（命题 4 明确**不承诺**常数界，这里只记录事实）。
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import os
import random
import sys
import types
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))

import aprime  # noqa: F401,E402
from aprime import groups as G  # noqa: E402
from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.analysis import feasibility_ilp as F  # noqa: E402
from aprime.availability import require_available  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem, make_problem  # noqa: E402
from aprime.quota import (QuotaSpec, closed_form_feasible, groups_of,  # noqa: E402
                          max_feasible_kappa, proportional_floors)
from mapus.data.instances import make_mapus_instance  # noqa: E402


def _load_pareto():
    path = os.path.join(_HERE, "experiments", "run_pareto_quota.py")
    spec = importlib.util.spec_from_file_location("pq_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def part_a(n: int, thetas: List[float], tiers: List[float]) -> dict:
    rows = []
    mismatch = 0
    for i in range(n):
        inst = make_mapus_instance("tdrive_small", i, source="tdrive",
                                   urban_source="osm")
        cands = build_candidates(inst, k=12, seed=311 + i)
        for theta in thetas:
            base = make_problem(inst, cands,
                                APrimeConfig(theta=theta, k_cand=12,
                                             budget=1e12, budget_kind="steps"))
            group_of = G.capability_groups(base, scheme="value")
            share = {g: s for g, s in G.group_shares(group_of).items()}
            k0 = 12
            floors_full = proportional_floors(share, k0, 1.0)
            need = 0.0
            from aprime.quota import eligible_cost_map

            costs = eligible_cost_map(base)
            for g, L in floors_full.items():
                pool = sorted(costs[w] for w in costs if group_of.get(w) == g)
                need += float(sum(pool[:L]))
            for tier in tiers:
                budget = need * tier if need > 0 else make_problem(
                    inst, cands, APrimeConfig(theta=theta, k_cand=12)).budget
                prob = make_problem(inst, cands,
                                    APrimeConfig(theta=theta, k_cand=12,
                                                 budget=budget, budget_kind="steps"))
                kap = max_feasible_kappa(prob, group_of, k0, share=share)
                i_star = round(kap * k0)
                floors_at = proportional_floors(share, k0, kap)
                spec_k = QuotaSpec(lower=floors_at)
                cf_k = closed_form_feasible(prob, spec_k, group_of)[0]
                ilp_k = F.feasible(prob, spec_k, group_of).feasible
                ok = cf_k == ilp_k and cf_k
                # 第一个下界严格增大的网格点，必须不可行（与 MILP 一致）
                next_strict = None
                for j in range(i_star + 1, k0 + 1):
                    fj = proportional_floors(share, k0, j / max(1, k0))
                    if any(fj[g] != floors_at.get(g, 0) for g in share):
                        next_strict = j
                        break
                expect_next_ok = next_strict is None
                if next_strict is not None:
                    spec_n = QuotaSpec(lower=fj)
                    cf_n = closed_form_feasible(prob, spec_n, group_of)[0]
                    ilp_n = F.feasible(prob, spec_n, group_of).feasible
                    expect_next_ok = (not cf_n) and (cf_n == ilp_n)
                ok_next = expect_next_ok
                if not ok:
                    mismatch += 1
                if not ok_next:
                    mismatch += 1
                rows.append({"instance": i, "theta": theta, "tier": tier,
                             "kappa_eff": kap, "i_star": i_star, "k0": k0,
                             "closed_ok": cf_k, "ilp_ok": ilp_k,
                             "next_strict": next_strict,
                             "next_infeasible_ok": ok_next})
    return {"rows": rows, "mismatch": mismatch, "n": len(rows)}


# ---------------------------------------------------------------- B：小实例


def _cand(wid: str, cells, steps: int, sat: float = 0.9) -> Candidate:
    seq = [int(c) for c in cells]
    seq = seq + [seq[-1]] * max(0, steps - len(seq))
    return Candidate(wid=wid, path=tuple((c, 0, i) for i, c in enumerate(seq)),
                     cells=frozenset((int(c), 0) for c in cells), sat=float(sat))


def _problem(cands, budget: float) -> SelectionProblem:
    cfg = APrimeConfig(theta=0.0, budget_kind="steps", budget=float(budget))
    return SelectionProblem(instance=types.SimpleNamespace(budget=float(budget)),
                            candidates=list(cands), cfg=cfg)


def exact_opt_under_floors(prob: SelectionProblem, floors: Dict[str, int],
                           group_of: Dict[str, str]) -> Optional[int]:
    """枚举"每人至多一条路线"，返回满足下界的最大覆盖单元数；不可行返回 None。"""
    by: Dict[str, List[Candidate]] = {}
    for c in prob.candidates:
        if prob.is_eligible(c):
            by.setdefault(c.wid, []).append(c)
    wids = sorted(by)
    best = None
    for combo in itertools.product(*[[None] + by[w] for w in wids]):
        sel = [c for c in combo if c is not None]
        if not prob.feasible(sel):
            continue
        cnt: Dict[str, int] = {}
        for c in sel:
            for g in groups_of(group_of, c.wid):
                cnt[g] = cnt.get(g, 0) + 1
        if any(cnt.get(g, 0) < L for g, L in floors.items()):
            continue
        cov = len(set().union(*[c.cells for c in sel])) if sel else 0
        if best is None or cov > best:
            best = cov
    return best


def random_instance(rng: random.Random, n: int) -> dict:
    groups = ("tight", "two", "ample")
    cands: List[Candidate] = []
    group_of: Dict[str, str] = {}
    for u in range(n):
        wid = f"w{u}"
        group_of[wid] = rng.choice(groups)
        for _ in range(rng.randint(1, 2)):
            cands.append(_cand(wid, rng.sample(range(10), rng.randint(2, 4)),
                               rng.randint(2, 5)))
    budget = rng.randint(4, 3 * n)
    prob = _problem(cands, budget)
    share = G.group_shares(group_of)
    floors = proportional_floors(share, 6, 1.0)
    return {"problem": prob, "group_of": group_of, "floors": floors}


def part_b(n: int, seed: int = 45) -> dict:
    pq = _load_pareto()
    rng = random.Random(seed)
    rows = []
    completeness_viol = 0
    for i in range(n):
        inst = random_instance(rng, rng.randint(4, 7))
        prob, gof, floors = inst["problem"], inst["group_of"], inst["floors"]
        spec = QuotaSpec(lower=floors)
        diag = D.diagnose(prob, spec, gof, explain=False)
        sel, info = pq.quota_greedy(prob, spec, gof, max_k=10)
        opt = exact_opt_under_floors(prob, floors, gof)
        if diag.feasible and not info["floor_ok"]:
            completeness_viol += 1
        rows.append({"i": i, "feasible": diag.feasible, "floor_ok": info["floor_ok"],
                     "coverage_qg": info["coverage"], "opt_floors": opt,
                     "ratio": (None if opt in (None, 0)
                               else round(info["coverage"] / opt, 4)),
                     "floors": floors})
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
    return {"rows": rows, "completeness_violations": completeness_viol,
            "min_ratio": min(ratios) if ratios else None,
            "mean_ratio": round(sum(ratios) / len(ratios), 4) if ratios else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--small", type=int, default=40)
    ap.add_argument("--theta", default="0,0.3,0.6,0.9")
    ap.add_argument("--tiers", default="0.7,1.0")
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    ap.add_argument("--docs-dir", default=os.path.join(_HERE, "docs"))
    args = ap.parse_args()
    require_available("E1.1")
    thetas = [float(x) for x in args.theta.split(",") if x.strip()]
    tiers = [float(x) for x in args.tiers.split(",") if x.strip()]

    a = part_a(args.n, thetas, tiers)
    b = part_b(args.small)
    print(f"A. 真实 T-Drive：{a['n']} 格，κ_eff/闭式/MILP 不一致 {a['mismatch']}")
    print(f"B. 小实例：{b['rows'].__len__()} 个，完备性违反 {b['completeness_violations']}，"
          f"QG/OPT_L 比例 min={b['min_ratio']} mean={b['mean_ratio']}")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.docs_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "prop45_verify.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"part_a": a, "part_b": b}, fh, ensure_ascii=False, indent=2)

    lines = [
        "# P3 核验：命题 4 / 命题 5", "",
        f"## A. 真实 T-Drive 上的 κ_eff（{a['n']} 格，不一致 {a['mismatch']}）", "",
        "| θ | 预算档位 | κ_eff | i*/k0 | 闭式@κ_eff | MILP@κ_eff | 下界增点不可行 |",
        "|---:|---:|---:|---:|---|---|---|",
    ]
    for r in a["rows"][:24]:
        lines.append(f"| {r['theta']} | {r['tier']} | {r['kappa_eff']:.3f} | "
                     f"{r['i_star']}/{r['k0']} | {r['closed_ok']} | {r['ilp_ok']} | "
                     f"{r['next_infeasible_ok']} |")
    lines += [
        "",
        "## B. 小实例：两阶段贪心的完备性与覆盖", "",
        f"* 完备性违反（`diagnose` 可行但 QG 未满足硬下界）：**{b['completeness_violations']}**",
        f"* QG/OPT_L 覆盖比：min = {b['min_ratio']}，mean = {b['mean_ratio']}",
        "",
        "命题 4 只承诺完备性（可行 ⇒ 硬下界必达），不承诺常数覆盖比；"
        "上表 min 越低，说明「强制配额挤掉覆盖」越明显，正好量化了公平—覆盖的取舍。",
    ]
    out = os.path.join(args.docs_dir, "prop45_verify.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
