# -*- coding: utf-8 -*-
r"""A′ 覆盖保证的独立核验（研究路线 §7-B 的 B-1）。

    py -3.14 experiments\\run_greedy_bound_audit.py --n 120

背景：论文命题「两阶段贪心」条件 3 声称，在预留不损失（Δ=0）时，阶段 II 的增量
保留 $(1-1/e)$。但阶段 II 的实际约束是**背包**（剩余步数预算）+ 划分上界，而
$(1-1/e)$ 对背包约束下的子模最大化**需要 Sviridenko 型枚举修正**——这正是参考文献
\cite{sviridenko} 的内容；简单密度贪心本身没有该保证。

本脚本在同一批小实例上对照三件事，用于判定论文措辞是否成立：

| 求解器 | 说明 | 理论预期 |
|---|---|---|
| `density_greedy` | 现实现（阶段 II 的口径） | 背包下**无常数保证**；基数下（拟阵截断）有 1/2 |
| `sviridenko_greedy` | 枚举 ≤3 元 + 密度填充 | 背包下 ≥ (1−1/e) |
| `exact`（MILP） | 精确最优 OPT | — |

两种预算分别测：
* `count`：\|Ω\| ≤ B + 每人至多一条 = **划分拟阵的 B-截断**（仍是拟阵）→ 纯增益贪心 1/2；
* `steps`：Σ\|r_u\| ≤ B = **背包** → 密度贪心无常数保证。

输出每个 (预算类型, θ) 的 ratio min/mean/median、低于 (1−1/e) 与低于 1/2 的格数。
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
from typing import List, Sequence

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))

import aprime  # noqa: F401,E402
from aprime.analysis import stats as S  # noqa: E402
from aprime.availability import require_available  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.solvers.exact import exact  # noqa: E402
from aprime.solvers.greedy import greedy  # noqa: E402
from mapus.data.instances import make_mapus_instance  # noqa: E402

ONE_MINUS_INV_E = 1.0 - 1.0 / 2.718281828459045


def _unit(problem: SelectionProblem, c: Candidate) -> float:
    return 1.0 if problem.cfg.budget_kind == "count" else float(c.steps)


def _fill_density(problem: SelectionProblem, base: Sequence[Candidate],
                  elems: Sequence[Candidate]) -> List[Candidate]:
    """在 base 上用**密度**贪心填充（Δf/成本），与现实现一致。"""
    sel = list(base)
    used = {c.wid for c in sel}
    covered = set()
    for c in sel:
        covered |= c.cells
    cost = sum(_unit(problem, c) for c in sel)
    kind = problem.cfg.budget_kind
    while True:
        best, best_key = None, None
        for e in elems:
            if e.wid in used:
                continue
            u = 1.0 if kind == "count" else float(e.steps)
            if cost + u > problem.budget + 1e-9:
                continue
            gain = len(e.cells - covered)
            if gain <= 0:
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
    return sel


def sviridenko_greedy(problem: SelectionProblem, max_enum: int = 3):
    r"""Sviridenko 型：枚举 ≤max_enum 元初始集，剩余预算密度贪心填充，取最优。

    这是参考文献 \cite{sviridenko} 的算法骨架（枚举 + 贪心），也是 (1−1/e)
    保证成立的前提；用它与"简单密度贪心"对照，判定论文条件 3 的措辞归属。
    """
    elems = list(problem.eligible)
    best: List[Candidate] = []
    best_cov = -1
    for r in range(1, max_enum + 1):
        for combo in itertools.combinations(elems, r):
            wids = [c.wid for c in combo]
            if len(set(wids)) != len(wids):
                continue
            if sum(_unit(problem, c) for c in combo) > problem.budget + 1e-9:
                continue
            sel = _fill_density(problem, list(combo), elems)
            cov = problem.coverage(sel)
            if cov > best_cov:
                best, best_cov = sel, cov
    return best, {"solver": "sviridenko", "max_enum": max_enum}


def counterexample_overlap() -> dict:
    """构造性反例：证明**简单密度贪心在背包下无常数保证**。

    实例（steps 预算 B=100）：
    * ``A_1..A_60``：每人一条路线，成本 1，覆盖同一单元 ``x`` → 单看密度 1；
    * ``C``：成本 100，覆盖 ``x`` + 50 个独有单元 = 51 个 → 密度 0.51。

    密度贪心：首步选 A（密度 1 > 0.51），覆盖 ``{x}``；此后所有 A 的边际增益为 0，
    而 C 需 100 步 > 剩余 99 步 → 停在覆盖 1。
    OPT = C = 51。故比值 = 1/51 ≈ 0.02。
    把 51 继续放大（M↑）比值可任意趋 0 —— **无常数保证**。
    Sviridenko 枚举 1 元即包含 C，故比值 = 1，说明枚举修正才能恢复 (1−1/e)。
    """
    from aprime.model import Candidate as C_  # noqa: N814

    def mk(wid, cells, steps):
        path = tuple((x, y, 0) for (x, y) in cells) + ((0, 0, 0),) * max(0, steps - len(cells))
        return C_(wid=wid, path=path, cells=frozenset(cells), sat=1.0, tag="ce")

    B, M = 100.0, 50
    cands = []
    for j in range(60):
        cands.append(mk(f"A{j}", [(0, 0)], 1))
    cands.append(mk("C", [(0, 0)] + [(k + 1, 0) for k in range(M)], int(B)))
    prob = SelectionProblem(
        instance=type("I", (), {"budget": B, "nx": 64, "ny": 64})(),
        candidates=cands,
        cfg=APrimeConfig(theta=0.0, budget=B, budget_kind="steps", k_cand=4),
    )
    dg, _ = greedy(prob, ratio=True)
    gn, _ = greedy(prob, ratio=False)
    sv, _ = sviridenko_greedy(prob, max_enum=3)
    opt, _ = exact(prob, time_limit=20.0)
    cov_opt = prob.coverage(opt)
    return {
        "budget": B, "M": M,
        "opt": cov_opt,
        "density_cov": prob.coverage(dg), "density_ratio": round(prob.coverage(dg) / cov_opt, 4),
        "gain_cov": prob.coverage(gn), "gain_ratio": round(prob.coverage(gn) / cov_opt, 4),
        "sviridenko_cov": prob.coverage(sv),
        "sviridenko_ratio": round(prob.coverage(sv) / cov_opt, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="tdrive_small")
    ap.add_argument("--n", type=int, default=120, help="随机小实例数")
    ap.add_argument("--k", type=int, default=4, help="候选池小（保证可枚举）")
    ap.add_argument("--theta", default="0,0.3,0.6")
    ap.add_argument("--budgets", default="count,steps")
    ap.add_argument("--source", default="tdrive")
    ap.add_argument("--urban", choices=["osm", "synthetic"], default="osm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()
    require_available("E1.1")
    thetas = [float(x) for x in args.theta.split(",") if x.strip()]
    budgets = [b.strip() for b in args.budgets.split(",") if b.strip()]
    rng = random.Random(args.seed)

    rows = []
    for kind in budgets:
        for theta in thetas:
            for i in range(args.n):
                inst = make_mapus_instance(args.setting, i % 20, source=args.source,
                                           urban_source=args.urban)
                cands = build_candidates(inst, k=args.k, seed=args.seed + i)
                # count 预算取"能选 3 人"的基数；steps 预算用数据默认
                cfg = APrimeConfig(theta=theta, k_cand=args.k,
                                   budget_kind=kind,
                                   budget=(3.0 if kind == "count" else None))
                prob = SelectionProblem(instance=inst, candidates=cands, cfg=cfg)
                if not prob.eligible:
                    continue
                opt_sel, _ = exact(prob, time_limit=20.0)
                opt = prob.coverage(opt_sel)
                if opt <= 0:
                    continue
                den, _ = greedy(prob, ratio=False)      # 纯增益（基数口径）
                dg, _ = greedy(prob, ratio=True)        # 密度（步数口径）
                sv, _ = sviridenko_greedy(prob, max_enum=3)
                rows.append({
                    "budget_kind": kind, "theta": theta, "instance": i,
                    "opt": opt,
                    "density_ratio": prob.coverage(dg) / opt,
                    "gain_ratio": prob.coverage(den) / opt,
                    "sviridenko_ratio": prob.coverage(sv) / opt,
                    "n_eligible": len(prob.eligible),
                })
            print(f"[{kind} θ={theta}] done {args.n}", flush=True)

    summary = {}
    for kind in budgets:
        for theta in thetas:
            part = [r for r in rows if r["budget_kind"] == kind and r["theta"] == theta]
            if not part:
                continue
            d = S.describe([r["density_ratio"] for r in part])
            g = S.describe([r["gain_ratio"] for r in part])
            s = S.describe([r["sviridenko_ratio"] for r in part])
            summary[f"{kind}_θ{theta}"] = {
                "budget_kind": kind, "theta": theta, "n": len(part),
                "density": d, "gain": g, "sviridenko": s,
                "density_below_1me": sum(r["density_ratio"] < ONE_MINUS_INV_E - 1e-9
                                         for r in part),
                "density_below_half": sum(r["density_ratio"] < 0.5 - 1e-9 for r in part),
                "sviridenko_below_1me": sum(r["sviridenko_ratio"] < ONE_MINUS_INV_E - 1e-9
                                            for r in part),
                "gain_below_half": sum(r["gain_ratio"] < 0.5 - 1e-9 for r in part),
                "worst_density": round(min(r["density_ratio"] for r in part), 4),
                "worst_gain": round(min(r["gain_ratio"] for r in part), 4),
            }

    # 构造性反例：证明背包下密度贪心无常数保证（与随机实例互证）
    ce = counterexample_overlap()

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, "greedy_bound_audit")
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"setting": args.setting, "n": args.n, "k": args.k,
                   "one_minus_inv_e": round(ONE_MINUS_INV_E, 6),
                   "counterexample": ce,
                   "summary": summary, "rows": rows}, fh, ensure_ascii=False, indent=2)

    lines = [
        "# A′ 覆盖保证独立核验（研究路线 §7-B B-1）", "",
        f"小实例 {args.n} 个/格，候选池 k={args.k}，OPT 由 MILP 精确求得。"
        f"理论参照：$1-1/e={ONE_MINUS_INV_E:.4f}$，基数下拟阵贪心下界 $1/2$。", "",
        "| 预算 | θ | n | 密度贪心 min | 密度贪心 mean | 纯增益 min | Sviridenko min |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary.values():
        lines.append(f"| {s['budget_kind']} | {s['theta']:.1f} | {s['n']} | "
                     f"{s['worst_density']:.4f} | {s['density']['mean']:.4f} | "
                     f"{s['worst_gain']:.4f} | {s['sviridenko']['mean']:.4f} |")
    lines += ["", "## 与理论界的对照", "",
              "| 预算 | θ | 密度贪心 < (1−1/e) | 密度贪心 < 1/2 | 纯增益 < 1/2 | Sviridenko < (1−1/e) |",
              "|---|---:|---:|---:|---:|---:|"]
    for s in summary.values():
        lines.append(f"| {s['budget_kind']} | {s['theta']:.1f} | {s['density_below_1me']}/{s['n']} | "
                     f"{s['density_below_half']}/{s['n']} | {s['gain_below_half']}/{s['n']} | "
                     f"{s['sviridenko_below_1me']}/{s['n']} |")
    lines += ["", "## 构造性反例（硬证据）", "",
              f"预算 B={ce['budget']:.0f}：60 条“高密度但全重叠”路线（成本 1、覆盖同一单元）"
              f"+ 1 条低密度大覆盖路线（成本 {ce['budget']:.0f}、覆盖 {ce['opt']} 单元）。", "",
              "| 求解器 | 覆盖 | 相对 OPT |", "|---|---:|---:|",
              f"| 密度贪心（现实现） | {ce['density_cov']} | **{ce['density_ratio']:.4f}** |",
              f"| 纯增益贪心 | {ce['gain_cov']} | {ce['gain_ratio']:.4f} |",
              f"| Sviridenko 枚举贪心 | {ce['sviridenko_cov']} | **{ce['sviridenko_ratio']:.4f}** |",
              f"| 精确 OPT | {ce['opt']} | 1.0000 |", "",
              "把上例的独有单元数继续放大，密度贪心比值可任意趋 0 —— 这不是随机实例的偶然，"
              "而是背包下密度贪心的结构缺陷；枚举修正（Sviridenko/Khuller）才恢复 (1−1/e)。", "",
              "## 判定", "",
              "* **count（基数，拟阵截断）**：纯增益贪心的理论下界是 1/2；若实测 `纯增益 < 1/2` 为 0 格，"
              "则命题的条件 3 在基数口径下与理论一致；",
              "* **steps（背包）**：密度贪心**没有** (1−1/e) 保证；若出现 `密度贪心 < (1−1/e)` 甚至 `< 1/2` 的格子，"
              "则论文条件 3 把 (1−1/e) 归属给“阶段 II 密度贪心”属于**过度声明**，应改为"
              "“阶段 II 采用 Sviridenko 枚举贪心时成立，本文实现只给经验结果”；",
              "* Sviridenko 列用于交叉验证：若其也低于 (1−1/e)，需检查实现或说明 (1−1/e) 是渐近/上界口径。"]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in
                          ("worst_density", "worst_gain", "density_below_half",
                           "gain_below_half", "sviridenko_below_1me")}
                      for k, v in summary.items()}, ensure_ascii=False)[:900])
    print("wrote", stem + ".json")
    print("wrote", stem + ".md")


if __name__ == "__main__":
    main()
