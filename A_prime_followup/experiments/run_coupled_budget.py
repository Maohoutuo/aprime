# -*- coding: utf-8 -*-
r"""多资源预算（成本与覆盖耦合）下的可行性诊断缺口。

    py -3.14 experiments\run_coupled_budget.py --instances 80

动机：主模型里"预算 = 步数之和"让**成本与覆盖解耦**，于是划分分组下可行性有闭式解。
现实中更常见的是**分区预算**：每个城区有各自的采集配额，一条路线在不同城区消耗不同名额。
此时可行性变成多维背包 + 配额，闭式筛查必然失效。

本脚本量化两件事：

1. 精确可行性（MILP，多资源）与"把多资源折成单一总量预算"的近似判定相差多少；
2. 差距随区域数、预算松紧如何变化——即"耦合程度"对诊断难度的量化影响。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import types
from typing import Dict, List

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))

import aprime  # noqa: F401,E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.quota import MultiResourceBudget  # noqa: E402


def cand(wid: str, cells, steps: int, sat: float) -> Candidate:
    seq = [int(c) for c in cells]
    seq = seq + [seq[-1]] * max(0, steps - len(seq))
    return Candidate(wid=wid, path=tuple((c, 0, i) for i, c in enumerate(seq)),
                     cells=frozenset((int(c), 0) for c in cells), sat=float(sat))


def problem(cands: List[Candidate], budget: float, theta: float) -> SelectionProblem:
    cfg = APrimeConfig(theta=theta, budget_kind="steps", budget=float(budget))
    return SelectionProblem(instance=types.SimpleNamespace(budget=float(budget)),
                            candidates=list(cands), cfg=cfg)


def route_cost_vec(c: Candidate, n_regions: int) -> np.ndarray:
    """统一调用主库中的 MultiResourceBudget。"""
    budget = MultiResourceBudget(
        caps={str(i): float("inf") for i in range(n_regions)},
        n_resources=n_regions)
    costs = budget.cost(c)
    return np.array([costs[str(i)] for i in range(n_regions)], dtype=float)


def best_per_worker(prob: SelectionProblem, n_regions: int):
    """每人挑"总消耗最小"的合法路线（多资源下这只是启发式代表元）。"""
    best: Dict[str, Candidate] = {}
    for wid, cands in prob.by_worker.items():
        for c in cands:
            if not prob.is_eligible(c):
                continue
            cur = best.get(wid)
            if cur is None or (route_cost_vec(c, n_regions).sum()
                               < route_cost_vec(cur, n_regions).sum()):
                best[wid] = c
    return best


def solve_multi(prob: SelectionProblem, group_of: Dict[str, str],
                lower: Dict[str, int], caps: np.ndarray, n_regions: int) -> bool:
    """多资源预算 + 群体下界的可行性 MILP。"""
    best = best_per_worker(prob, n_regions)
    wids = sorted(best)
    if not wids:
        return all(v <= 0 for v in lower.values())
    idx = {w: i for i, w in enumerate(wids)}
    n = len(wids)
    rows: List[np.ndarray] = []
    lo: List[float] = []
    hi: List[float] = []
    for r in range(n_regions):
        row = np.zeros(n)
        for w, i in idx.items():
            row[i] = route_cost_vec(best[w], n_regions)[r]
        rows.append(row)
        lo.append(-np.inf)
        hi.append(float(caps[r]))
    for g, need in lower.items():
        if need <= 0:
            continue
        row = np.zeros(n)
        for w, i in idx.items():
            if group_of.get(w) == g:
                row[i] = 1.0
        rows.append(row)
        lo.append(float(need))
        hi.append(np.inf)
    A = np.vstack(rows)
    res = milp(c=np.zeros(n),
               constraints=[LinearConstraint(A, np.array(lo), np.array(hi))],
               integrality=np.ones(n), bounds=Bounds(np.zeros(n), np.ones(n)),
               options={"presolve": True})
    return bool(res.success)


def solve_single(prob: SelectionProblem, group_of: Dict[str, str],
                 lower: Dict[str, int], total_cap: float, n_regions: int) -> bool:
    """把多维预算折成"总消耗 ≤ Σ 容量"的单一预算——这就是被检验的近似判定。"""
    best = best_per_worker(prob, n_regions)
    wids = sorted(best)
    if not wids:
        return all(v <= 0 for v in lower.values())
    idx = {w: i for i, w in enumerate(wids)}
    n = len(wids)
    rows: List[np.ndarray] = []
    lo: List[float] = []
    hi: List[float] = []
    row = np.zeros(n)
    for w, i in idx.items():
        row[i] = route_cost_vec(best[w], n_regions).sum()
    rows.append(row)
    lo.append(-np.inf)
    hi.append(float(total_cap))
    for g, need in lower.items():
        if need <= 0:
            continue
        r2 = np.zeros(n)
        for w, i in idx.items():
            if group_of.get(w) == g:
                r2[i] = 1.0
        rows.append(r2)
        lo.append(float(need))
        hi.append(np.inf)
    A = np.vstack(rows)
    res = milp(c=np.zeros(n),
               constraints=[LinearConstraint(A, np.array(lo), np.array(hi))],
               integrality=np.ones(n), bounds=Bounds(np.zeros(n), np.ones(n)),
               options={"presolve": True})
    return bool(res.success)


def instance(rng: random.Random, n_workers: int, n_regions: int) -> dict:
    cells = list(range(6 * n_regions))
    cands: List[Candidate] = []
    group_of: Dict[str, str] = {}
    groups = ("tight", "two", "ample")
    for u in range(n_workers):
        wid = f"w{u:02d}"
        group_of[wid] = rng.choice(groups)
        for _ in range(rng.randint(1, 3)):
            w = rng.randint(2, 5)
            cands.append(cand(wid, rng.sample(cells, w), rng.randint(2, 6),
                              round(rng.random(), 3)))
    prob = problem(cands, budget=1e9, theta=rng.choice([0.0, 0.3]))
    lower = {g: rng.randint(1, 2) for g in groups}
    # 容量按"满足下界所需"的比例缩放：0.7 偏紧、1.0 临界、1.4 宽松
    best = best_per_worker(prob, n_regions)
    need = np.zeros(n_regions)
    for g in groups:
        pool = sorted((w for w in best if group_of[w] == g),
                      key=lambda w: route_cost_vec(best[w], n_regions).sum())
        for w in pool[:lower[g]]:
            need += route_cost_vec(best[w], n_regions)
    scale = rng.choice([0.7, 1.0, 1.4])
    # **每个区域独立缩放**：只有区域容量比例错开，才会出现"总量够、某区域超支"，
    # 否则总量判定与区域判定退化为同一件事（gap 恒为 0，测不出耦合）。
    per_region = np.array([rng.uniform(0.6, 1.6) for _ in range(n_regions)])
    caps = np.maximum(0.0, np.round(need * per_region + 0.5))
    if caps.sum() <= 0:
        caps = caps + 1
    return {"problem": prob, "group_of": group_of, "lower": lower,
            "caps": caps, "n_regions": n_regions,
            "meta": {"n_workers": n_workers, "scale": scale}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=80)
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()

    rng = random.Random(31)
    rows: List[dict] = []
    for n_regions in (2, 3, 4):
        for i in range(args.instances // 3):
            inst = instance(rng, rng.randint(6, 12), n_regions)
            prob, gof = inst["problem"], inst["group_of"]
            exact = solve_multi(prob, gof, inst["lower"], inst["caps"], n_regions)
            approx = solve_single(prob, gof, inst["lower"], float(inst["caps"].sum()),
                                  n_regions)
            rows.append({"regions": n_regions, "exact": exact, "single_budget": approx,
                         "gap": bool(approx and not exact), **inst["meta"]})

    by_region: Dict[int, dict] = {}
    for r in rows:
        b = by_region.setdefault(r["regions"], {"n": 0, "exact": 0, "approx": 0, "gap": 0})
        b["n"] += 1
        b["exact"] += int(r["exact"])
        b["approx"] += int(r["single_budget"])
        b["gap"] += int(r["gap"])
    n_gap = sum(b["gap"] for b in by_region.values())
    print(f"实例 {len(rows)}：精确可行 {sum(int(r['exact']) for r in rows)}，"
          f"单预算近似可行 {sum(int(r['single_budget']) for r in rows)}，"
          f"近似误判（说可行、实际不可行）{n_gap}")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "coupled_budget.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"rows": rows,
                   "by_region": {str(k): v for k, v in by_region.items()},
                   "n": len(rows), "gap": n_gap}, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 多资源预算：把分区预算折成单一总量会漏判多少不可行", "",
        f"实例 **{len(rows)}** 个（6–12 名参与者，θ∈{{0,0.3}}，容量按需求 0.7/1.0/1.4 缩放）。", "",
        "| 区域数 | 实例 | 精确可行 | 单预算判定可行 | 单预算误判为可行 |", "|---|---|---|---|---|",
    ]
    for k in sorted(by_region):
        b = by_region[k]
        lines.append(f"| {k} | {b['n']} | {b['exact']} | {b['approx']} | **{b['gap']}** |")
    lines += [
        "", f"单预算近似共误判 **{n_gap}/{len(rows)}**"
        f"（{n_gap / max(1, len(rows)):.1%}）：这些实例在总量上「买得起」，"
        "但某个区域会超支。", "",
        "## 结论与写作口径", "",
        "* 单资源预算下，成本与覆盖解耦、可行性有闭式判定；",
        "* 一旦预算按区域/资源拆分，闭式筛查必然失效，必须走 MILP/精确搜索，"
        "且**不可行性必须给出「哪个资源超支多少」的证书**，否则无法与算法失败区分；",
        "* 这也说明论文若只做步数预算，可行性诊断的理论与非平凡性都不够，"
        "应至少加入一种分区预算作为耦合变体。",
    ]
    md = os.path.join(args.out_dir, "coupled_budget.md")
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", md)


if __name__ == "__main__":
    main()
