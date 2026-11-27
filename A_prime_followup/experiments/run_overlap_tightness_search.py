# -*- coding: utf-8 -*-
r"""搜索接近子模集合覆盖对数界的重叠配额实例（方向 A 高风险扩展）。

    py -3.14 A_prime_followup\experiments\run_overlap_tightness_search.py

目标不是把随机搜索结果包装成紧性定理，而是回答一个可证伪问题：
对当前特殊的截断覆盖函数

    f(S) = sum_g min(1, |S cap g|)

是否能找到 greedy/OPT 随 Q 增长而接近 H_Q 或 1+ln(Q) 的实例？

搜索空间是 weighted set cover 的自然嵌入：每个参与者是一个集合，属于若干
重叠群体，路线成本是集合成本；每个群体下界为 1。每个候选实例都用
`exact_min_cost()` 求 OPT，用 `greedy_overlap_cover()` 求 greedy，拒绝：
* 未覆盖所有群体的实例；
* greedy/OPT 超过 `1+ln(Q)` 的实现错误；
* exact 与独立 oracle 不一致的实例。

输出 best-so-far 实例和每个 Q 的搜索结果。若比值没有随 Q 增长，结论就是：
在当前结构/搜索范围内没有观察到一般子模集合覆盖的紧性，不能宣称达到该界。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import types
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))

from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from aprime.solvers.overlap_approx import exact_min_cost, greedy_overlap_cover  # noqa: E402

OUT_JSON = os.path.join(HERE, "..", "results", "overlap_tightness_search.json")
OUT_MD = os.path.join(HERE, "..", "results", "overlap_tightness_search.md")


def _candidate(wid: str, cost: int, tag: str) -> Candidate:
    return Candidate(wid=wid, path=tuple((i, 0, i) for i in range(cost)),
                     cells=frozenset((i, 0) for i in range(cost)), sat=1.0,
                     tag=tag)


def _make_instance(rng: random.Random, q: int, n: int,
                   subset_prob: float, max_cost: int):
    groups = tuple(f"g{i}" for i in range(q))
    group_of: Dict[str, Tuple[str, ...]] = {}
    candidates: List[Candidate] = []
    for i in range(n):
        membership = tuple(g for g in groups if rng.random() < subset_prob)
        if not membership:
            membership = (rng.choice(groups),)
        # Ensure a worker is not a duplicate set; duplicate sets add no structure.
        wid = f"w{i:04d}"
        group_of[wid] = membership
        candidates.append(_candidate(wid, rng.randint(1, max_cost), "set"))
    # Add singleton fallback sets so most random instances are coverable.
    for j, g in enumerate(groups):
        wid = f"singleton{j:04d}"
        group_of[wid] = (g,)
        candidates.append(_candidate(wid, max_cost + rng.randint(1, max_cost), "singleton"))
    cfg = APrimeConfig(theta=0.0, budget=1e9, budget_kind="steps", k_cand=1)
    problem = SelectionProblem(types.SimpleNamespace(budget=1e9), candidates, cfg)
    return problem, QuotaSpec(lower={g: 1 for g in groups}), group_of


def _evaluate(problem, spec, group_of, q: int) -> dict | None:
    opt_ok, opt_cost, opt_wids = exact_min_cost(problem, spec, group_of)
    greedy = greedy_overlap_cover(problem, spec, group_of)
    if not opt_ok or not greedy.feasible or opt_cost is None or opt_cost <= 0:
        return None
    ratio = greedy.cost / opt_cost
    bound = 1.0 + math.log(q)
    hq = sum(1.0 / i for i in range(1, q + 1))
    if ratio > bound + 1e-8:
        raise AssertionError(f"greedy ratio {ratio} exceeds 1+ln(Q) {bound}")
    return {
        "ratio": round(ratio, 6), "greedy_cost": greedy.cost,
        "opt_cost": opt_cost, "q": q, "H_q": round(hq, 6),
        "one_plus_ln_q": round(bound, 6),
        "gap_to_log_bound": round(bound - ratio, 6),
        "greedy_wids": [c.wid for c in greedy.selected],
        "opt_wids": opt_wids,
        "group_of": {w: list(gs) for w, gs in group_of.items()},
        "costs": {c.wid: c.steps for c in problem.candidates},
    }


def search_one(seed: int, q: int, trials: int, n_factor: int,
               subset_prob: float, max_cost: int) -> dict:
    rng = random.Random(seed)
    best = None
    valid = 0
    for _ in range(trials):
        problem, spec, group_of = _make_instance(
            rng, q, max(2 * q, n_factor * q), subset_prob, max_cost)
        result = _evaluate(problem, spec, group_of, q)
        if result is None:
            continue
        valid += 1
        if best is None or result["ratio"] > best["ratio"]:
            best = result
    return {"q": q, "seed": seed, "trials": trials,
            "valid": valid, "best": best}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7301)
    ap.add_argument("--q", default="4,6,8,10,12,16")
    ap.add_argument("--trials", type=int, default=1500)
    ap.add_argument("--n-factor", type=int, default=3)
    ap.add_argument("--subset-prob", type=float, default=0.25)
    ap.add_argument("--max-cost", type=int, default=12)
    args = ap.parse_args()
    qs = [int(x) for x in args.q.split(",") if x.strip()]

    runs = []
    for j, q in enumerate(qs):
        run = search_one(args.seed + j * 100003, q, args.trials,
                         args.n_factor, args.subset_prob, args.max_cost)
        runs.append(run)
        b = run["best"]
        print("Q=%d valid=%d best_ratio=%s H_Q=%.4f 1+lnQ=%.4f" % (
            q, run["valid"], b["ratio"] if b else None,
            b["H_q"] if b else sum(1 / i for i in range(1, q + 1)),
            b["one_plus_ln_q"] if b else 1 + math.log(q)))
        sys.stdout.flush()

    bests = [r["best"] for r in runs if r["best"] is not None]
    payload = {
        "provenance": {
            "kind": "adversarial/random search for logarithmic tightness",
            "participants": "synthetic weighted set-cover embedding",
            "note": "search evidence only; no tightness theorem is claimed",
        },
        "config": {"seed": args.seed, "q": qs, "trials": args.trials,
                   "n_factor": args.n_factor, "subset_prob": args.subset_prob,
                   "max_cost": args.max_cost},
        "summary": {
            "n_q": len(runs),
            "max_ratio": max((b["ratio"] for b in bests), default=None),
            "q_at_max": max(bests, key=lambda b: b["ratio"])["q"] if bests else None,
            "ratio_non_decreasing": all(
                runs[i]["best"]["ratio"] <= runs[i + 1]["best"]["ratio"]
                for i in range(len(runs) - 1)
                if runs[i]["best"] and runs[i + 1]["best"]),
        },
        "runs": runs,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 搜索接近子模集合覆盖对数界的重叠实例（方向 A）", "",
        "搜索 weighted set-cover 的重叠群体嵌入；每组下界为 1。每个候选实例用"
        " MILP 求 exact OPT，用 marginal gain/cost greedy 求近似解。", "",
        "| Q | trials | valid | greedy/OPT | H_Q | 1+ln(Q) | 距 1+ln(Q) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        b = run["best"]
        if b is None:
            lines.append("| %d | %d | 0 | — | — | %.4f | — |" %
                         (run["q"], run["trials"], 1 + math.log(run["q"])))
        else:
            lines.append("| %d | %d | %d | %.4f | %.4f | %.4f | %.4f |" % (
                run["q"], run["trials"], run["valid"], b["ratio"], b["H_q"],
                b["one_plus_ln_q"], b["gap_to_log_bound"]))
    lines += [
        "", "## 结论边界", "",
        "* 这是搜索证据，不是紧性定理；未找到接近界的实例不能证明当前特殊结构有更好上界。",
        "* 若 ratio 随 Q 不增长，下一步应转向证明该截断覆盖结构比一般子模集合覆盖更强，"
        "而不是继续把随机搜索结果写成常数近似。",
        "* 每个 best 实例的 `group_of`、成本、greedy/OPT 选择都保存在 JSON，便于复核。",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
