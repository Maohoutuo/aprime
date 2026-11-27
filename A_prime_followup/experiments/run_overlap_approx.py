# -*- coding: utf-8 -*-
r"""重叠群体近似算法实验（方向 A）。

    py -3.14 A_prime_followup\experiments\run_overlap_approx.py

* exact feasibility: `diagnose()` (enumeration when tractable, MILP otherwise);
* exact minimum cost: MILP oracle for the empirical approximation ratio;
* greedy: marginal quota gain / cheapest-route cost.

For `f(S)=sum_g min(L_g, |S∩g|)`, standard submodular set-cover analysis gives
`cost(greedy) <= (1 + ln Q) OPT`, where `Q=sum_g L_g`. This is logarithmic in Q,
not a constant independent of Q. The experiment checks implementation quality; it does
not establish or replace that proof.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import types
from statistics import mean
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))

from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from aprime.solvers.overlap_approx import (exact_min_cost,
                                             greedy_overlap_cover)  # noqa: E402

OUT_JSON = os.path.join(HERE, "..", "results", "overlap_approx.json")
OUT_MD = os.path.join(HERE, "..", "results", "overlap_approx.md")


def cand(wid: str, groups: Tuple[str, ...], cost: int, tag: str) -> Candidate:
    # group membership lives outside Candidate; path/cells only provide a cost.
    path = tuple((i, 0, i) for i in range(cost))
    return Candidate(wid=wid, path=path,
                     cells=frozenset((i, 0) for i in range(cost)),
                     sat=1.0, tag=tag)


def make_instance(rng: random.Random, n: int, g: int,
                  overlap_prob: float) -> Tuple[SelectionProblem, QuotaSpec, Dict[str, object]]:
    labels = tuple(f"g{i}" for i in range(g))
    group_of: Dict[str, object] = {}
    candidates: List[Candidate] = []
    for i in range(n):
        wid = f"w{i:03d}"
        membership = [labels[j] for j in range(g) if rng.random() < overlap_prob]
        if not membership:
            membership = [rng.choice(labels)]
        group_of[wid] = tuple(membership)
        for r in range(rng.randint(1, 3)):
            candidates.append(cand(wid, tuple(membership), rng.randint(1, 8), f"r{r}"))
    lower = {label: rng.randint(1, max(1, n // (2 * g))) for label in labels}
    # High budget isolates the overlap-cover problem from budget infeasibility.
    problem = SelectionProblem(types.SimpleNamespace(budget=float(n * 8)), candidates,
                               APrimeConfig(theta=0.0, budget=float(n * 8),
                                            budget_kind="steps", k_cand=3))
    return problem, QuotaSpec(lower=lower), group_of


def run(seed: int, instances: int, n: int, g: int, overlap_prob: float) -> dict:
    rng = random.Random(seed)
    rows = []
    for i in range(instances):
        problem, spec, group_of = make_instance(rng, n, g, overlap_prob)
        exact = D.diagnose(problem, spec, group_of, max_nodes=200_000, explain=False)
        opt_feasible, opt_cost, opt_wids = exact_min_cost(problem, spec, group_of)
        approx = greedy_overlap_cover(problem, spec, group_of)
        ratio_opt = (approx.cost / opt_cost
                     if approx.feasible and opt_feasible and opt_cost else None)
        rows.append({
            "instance": i, "n": n, "groups": g, "overlap_prob": overlap_prob,
            "exact_feasible": exact.feasible,
            "opt_min_cost": round(opt_cost, 4) if opt_cost is not None else None,
            "opt_selected": opt_wids,
            "greedy_feasible": approx.feasible,
            "greedy_cost": round(approx.cost, 4),
            "lower_bound": round(approx.lower_bound, 4)
            if approx.lower_bound != float("inf") else None,
            "ratio_to_opt": round(ratio_opt, 4) if ratio_opt is not None else None,
            "ratio_to_lower_bound": round(approx.ratio_to_lower_bound, 4)
            if approx.ratio_to_lower_bound is not None else None,
            "deficits": approx.deficits,
            "exact_status": exact.status,
        })
    feasible = [r for r in rows if r["exact_feasible"]]
    ratios = [r["ratio_to_opt"] for r in feasible
              if r["ratio_to_opt"] is not None]
    return {
        "config": {"seed": seed, "instances": instances, "n": n, "groups": g,
                   "overlap_prob": overlap_prob},
        "summary": {
            "exact_feasible": len(feasible),
            "greedy_fail_on_exact_feasible": sum(
                r["exact_feasible"] and not r["greedy_feasible"] for r in rows),
            "ratio_to_opt_mean": round(mean(ratios), 4) if ratios else None,
            "ratio_to_opt_max": round(max(ratios), 4) if ratios else None,
            "ratio_n": len(ratios),
        },
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--instances", type=int, default=200)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--groups", type=int, default=3)
    ap.add_argument("--overlap-prob", type=float, default=0.55)
    ap.add_argument("--suite", action="store_true",
                    help="运行预设的四组规模/重叠率配置")
    args = ap.parse_args()
    if args.suite:
        configs = [(41, 300, 10, 3, 0.55),
                   (142, 400, 12, 4, 0.40),
                   (243, 300, 16, 5, 0.30),
                   (344, 250, 20, 6, 0.25)]
        runs = [run(*cfg) for cfg in configs]
        rows = [r for out in runs for r in out["rows"]]
        feasible = [r for r in rows if r["exact_feasible"]]
        ratios = [r["ratio_to_opt"] for r in feasible
                  if r["ratio_to_opt"] is not None]
        out = {
            "config": {"suite": True, "runs": [x["config"] for x in runs]},
            "summary": {
                "exact_feasible": len(feasible),
                "greedy_fail_on_exact_feasible": sum(
                    r["exact_feasible"] and not r["greedy_feasible"] for r in rows),
                "ratio_to_opt_mean": round(mean(ratios), 4) if ratios else None,
                "ratio_to_opt_max": round(max(ratios), 4) if ratios else None,
                "ratio_n": len(ratios),
            },
            "runs": runs,
            "rows": rows,
        }
    else:
        out = run(args.seed, args.instances, args.n, args.groups, args.overlap_prob)
    out["provenance"] = {
        "kind": "overlap quota-cover experiment",
        "participants": "synthetic",
        "note": "exact feasibility via diagnostics (enum or MILP); exact minimum cost via MILP;"
                "submodular-cover greedy and empirical greedy/OPT ratio",
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    s = out["summary"]
    ratio_lb = [r["ratio_to_lower_bound"] for r in out["rows"]
                if r.get("ratio_to_lower_bound") is not None]
    run_lines = []
    if "runs" in out:
        run_lines = []
        for x in out["runs"]:
            cs = x["config"]
            ss = x["summary"]
            run_lines.append("| %d | %d | %.2f | %d | %d | %d | %s | %s |" % (
                cs["n"], cs["groups"], cs["overlap_prob"], cs["instances"],
                ss["exact_feasible"], ss["greedy_fail_on_exact_feasible"],
                ss["ratio_to_opt_mean"], ss["ratio_to_opt_max"]))
        run_lines.append("")
    lines = [
        "# 重叠群体近似可行性（方向 A）", "",
        "合成重叠群体；可行性用 `diagnose()`（枚举或 MILP）作 exact oracle，"
        "最小成本 OPT 用 MILP。近似算法是 marginal quota gain / cost 贪心。", "",
        "**理论界**：令 `f(S)=Σ_g min(L_g, |S∩g|)`、`Q=Σ_g L_g`。`f` 单调子模且整数值；"
        "标准子模集合覆盖分析给出 `cost(greedy) ≤ (1+ln Q)·OPT`。这是对数界，"
        "不是与 Q 无关的常数近似。经验比只用于核对实现，不替代理论证明。", "",
    ]
    if "runs" in out:
        lines += [
            "| n | g | overlap | 实例 | exact 可行 | greedy 失败 | ratio 均值 | ratio 最大 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
            *run_lines,
            f"| **合计** | — | — | {sum(x['config']['instances'] for x in out['runs'])} | "
            f"{s['exact_feasible']} | {s['greedy_fail_on_exact_feasible']} | "
            f"{s['ratio_to_opt_mean']} | {s['ratio_to_opt_max']} |", "",
        ]
    else:
        lines += [
            "| exact 可行格 | greedy 失败格 | ratio_to_opt 均值 | ratio_to_opt 最大 | "
            "ratio_to_LB 最大 | 样本数 |",
            "|---:|---:|---:|---:|---:|---:|",
            f"| {s['exact_feasible']} | {s['greedy_fail_on_exact_feasible']} | "
            f"{s['ratio_to_opt_mean']} | {s['ratio_to_opt_max']} | "
            f"{round(max(ratio_lb), 4) if ratio_lb else None} | {s['ratio_n']} |", "",
        ]
    lines += [
        "## 结论边界", "",
        "* `greedy_fail_on_exact_feasible > 0` 表示该贪心不是完备可行性判定器；",
        "* `ratio_to_opt` 用 MILP 精确 OPT 作分母，经验上衡量实现；实验最大值不是理论近似上界，",
        "  理论保证来自前述子模集合覆盖的 `1+ln Q` 界。",
        "* `ratio_to_LB` 相对 max-group 下界，明显大于 ratio_to_opt，说明该下界偏松，"
        "不能单独用来宣称近似质量。",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
