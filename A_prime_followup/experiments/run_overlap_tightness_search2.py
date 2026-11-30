r"""对数界 (1+ln Q) 紧性搜索：扩展随机搜索（对照版）。

    py -3.14 A_prime_followup\experiments\run_overlap_tightness_search2.py

目标：在“每人一条最便宜路线、每组下界 1、重叠群体”的重叠分组设置下，
实证检验 greedy/OPT 是否随 Q 增长而接近 H_Q 或 1+ln(Q)。

本脚本不再使用自编的确定性构造（此类构造极易手误，且早期尝试
均产生比值恒为 1 的退化实例，无法作为紧性证据），而是扩展
随机搜索：更大的 Q、更多的 trials、更宽的成本范围，以及更丰富的
重叠结构（每人属于多个群体、集合大小不等）。

每个候选实例都用 exact_min_cost() 求 OPT，用 greedy_overlap_cover()
求近似解，并拒绝比值超过 1+ln(Q) 的实例（否则视为实现 bug）。

输出：每个 Q 的 best-so-far ratio、是否随 Q 单调增长、与 H_Q /
1+ln(Q) 的差距。这是搜索证据，不是紧性定理；若比值不随 Q 增长，
结论是“在当前结构/搜索范围内未观察到对数紧性”。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))

from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from aprime.solvers.overlap_approx import exact_min_cost, greedy_overlap_cover  # noqa: E402

OUT_JSON = os.path.join(HERE, "..", "results", "overlap_tightness_search2.json")
OUT_MD = os.path.join(HERE, "..", "results", "overlap_tightness_search2.md")


def _candidate(wid: str, cost: int, tag: str) -> Candidate:
    return Candidate(wid=wid, path=tuple((i, 0, i) for i in range(cost)),
                     cells=frozenset((i, 0) for i in range(cost)), sat=1.0,
                     tag=tag)


def _make_random_instance(rng: random.Random, q: int, n: int,
                          subset_prob: float, max_cost: int,
                          add_singletons: bool):
    """随机重叠实例：每人属于若干群体，集合大小不等，成本不等。"""
    groups = tuple(f"g{i}" for i in range(q))
    group_of: Dict[str, Tuple[str, ...]] = {}
    candidates: List[Candidate] = []
    for i in range(n):
        membership = tuple(g for g in groups if rng.random() < subset_prob)
        if not membership:
            membership = (rng.choice(groups),)
        wid = f"w{i:04d}"
        group_of[wid] = membership
        candidates.append(_candidate(wid, rng.randint(1, max_cost), "set"))
    if add_singletons:
        for jj, g in enumerate(groups):
            wid = f"s{jj:04d}"
            group_of[wid] = (g,)
            # 单元素集合成本较高，避免贪心总是选它
            candidates.append(_candidate(wid, max_cost + rng.randint(1,
                                                                 max_cost),
                                         "singleton"))
    return group_of, candidates


def _evaluate(q: int, group_of: Dict[str, Tuple[str, ...]],
              candidates: List[Candidate]) -> Optional[dict]:
    cfg = APrimeConfig(theta=0.0, budget=1e9, budget_kind="steps", k_cand=1)
    problem = SelectionProblem(types.SimpleNamespace(budget=1e9),
                               candidates, cfg)
    groups = sorted({g for m in group_of.values() for g in m})
    spec = QuotaSpec(lower={g: 1 for g in groups})
    opt_ok, opt_cost, _ = exact_min_cost(problem, spec, group_of)
    greedy = greedy_overlap_cover(problem, spec, group_of)
    if not opt_ok or not greedy.feasible or opt_cost is None \
            or opt_cost <= 0:
        return None
    ratio = greedy.cost / opt_cost
    bound = 1.0 + math.log(q)
    hq = sum(1.0 / i for i in range(1, q + 1))
    if ratio > bound + 1e-8:
        raise AssertionError(
            f"greedy ratio {ratio} exceeds 1+ln(Q) {bound} — possible bug")
    return {
        "ratio": round(ratio, 6), "greedy_cost": greedy.cost,
        "opt_cost": opt_cost, "q": q, "H_q": round(hq, 6),
        "one_plus_ln_q": round(bound, 6),
        "gap_to_log_bound": round(bound - ratio, 6),
    }


def run_random(qs: List[int], trials_per_q: int, seed: int,
               n_factor: int, subset_prob: float, max_cost: int,
               add_singletons: bool) -> List[dict]:
    rng = random.Random(seed)
    runs = []
    for j, q in enumerate(qs):
        best = None
        valid = 0
        ratios = []
        for _ in range(trials_per_q):
            n = max(2 * q, n_factor * q)
            group_of, candidates = _make_random_instance(
                rng, q, n, subset_prob, max_cost, add_singletons)
            res = _evaluate(q, group_of, candidates)
            if res is None:
                continue
            valid += 1
            ratios.append(res["ratio"])
            if best is None or res["ratio"] > best["ratio"]:
                best = res
        runs.append({"q": q, "seed": seed + j, "trials": trials_per_q,
                     "valid": valid, "best": best,
                     "ratios_mean": round(mean(ratios), 6) if ratios else None,
                     "ratios_max": round(max(ratios), 6) if ratios else None})
        b = best
        print(f"Q={q} valid={valid} best_ratio="
              f"{b['ratio'] if b else None} "
              f"(mean={runs[-1]['ratios_mean']}, max={runs[-1]['ratios_max']}) "
              f"H_Q={b['H_q'] if b else None} 1+lnQ={b['one_plus_ln_q'] if b else None}")
        sys.stdout.flush()
    return runs


from statistics import mean  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qs", default="4,6,8,10,12,16,20,24,30",
                    help="Q 值列表（逗号分隔）")
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--n-factor", type=int, default=3)
    ap.add_argument("--subset-prob", type=float, default=0.25)
    ap.add_argument("--max-cost", type=int, default=12)
    ap.add_argument("--no-singleton", action="store_true",
                    help="不加单元素集合，使实例更紧凑")
    ap.add_argument("--seed", type=int, default=7301)
    args = ap.parse_args()

    qs = [int(x) for x in args.qs.split(",") if x.strip()]
    runs = run_random(qs, args.trials, args.seed, args.n_factor,
                      args.subset_prob, args.max_cost,
                      not args.no_singleton)

    valid_runs = [r for r in runs if r["best"] is not None]
    bests = [r["best"] for r in valid_runs]
    summary = {
        "qs": qs,
        "trials_per_q": args.trials,
        "n_factor": args.n_factor,
        "subset_prob": args.subset_prob,
        "max_cost": args.max_cost,
        "add_singletons": not args.no_singleton,
        "n_q": len(runs),
        "n_valid": len(valid_runs),
        "max_ratio": max((b["ratio"] for b in bests), default=None),
        "q_at_max": max(bests, key=lambda b: b["ratio"])["q"] if bests else None,
        "mean_ratio_at_max_q": None,
        "ratio_non_decreasing": all(
            runs[i]["best"]["ratio"] <= runs[i + 1]["best"]["ratio"]
            for i in range(len(runs) - 1)
            if runs[i]["best"] and runs[i + 1]["best"]),
    }
    if bests:
        q_at_max = summary["q_at_max"]
        for r in valid_runs:
            if r["q"] == q_at_max:
                summary["mean_ratio_at_max_q"] = r["ratios_mean"]
                break

    payload = {
        "provenance": {
            "kind": "extended random tightness search for (1+ln Q) bound",
            "participants": "synthetic weighted set-cover embedding",
            "note": "search evidence only; no tightness theorem is claimed. "
                    "No deterministic construction is used (hand-crafted ones "
                    "degenerate to ratio 1).",
        },
        "config": {"qs": qs, "trials_per_q": args.trials,
                   "n_factor": args.n_factor,
                   "subset_prob": args.subset_prob, "max_cost": args.max_cost,
                   "add_singletons": not args.no_singleton,
                   "seed": args.seed},
        "runs": runs,
        "summary": summary,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 对数界 (1+ln Q) 紧性搜索：扩展随机搜索", "",
        "设定：每人一条最便宜路线、每组下界 L_g=1、重叠群体，单预算。",
        "每个候选实例用 MILP 求 exact OPT，用 marginal gain/cost greedy 求近似解。",
        "拒绝比值超过 1+ln(Q) 的实例（否则视为实现 bug）。", "",
        "## 结果（按 Q 汇总）", "",
        "| Q | trials | valid | best greedy/OPT | mean | max | H_Q | 1+ln(Q) | 差距 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        b = run["best"]
        if b is None:
            lines.append(f"| {run['q']} | {run['trials']} | 0 | — | — | — | "
                         f"{1 + math.log(run['q']):.4f} | — | — |")
        else:
            lines.append(f"| {run['q']} | {run['trials']} | {run['valid']} | "
                         f"{b['ratio']:.4f} | {run['ratios_mean']:.4f} | "
                         f"{run['ratios_max']:.4f} | {b['H_q']:.4f} | "
                         f"{b['one_plus_ln_q']:.4f} | "
                         f"{b['gap_to_log_bound']:.4f} |")
    lines += [
        "", "## 汇总", "",
        f"* 测试 Q 值：{qs}，每 Q {args.trials} 个 trials。",
        f"* 有效实例：{summary['n_valid']}/{summary['n_q']} 个 Q 值至少有一个有效实例。",
        f"* 最大比值：{summary['max_ratio']}（在 Q={summary['q_at_max']} 处）。",
        f"* 该 Q 处的平均比值：{summary['mean_ratio_at_max_q']}。",
        f"* 比值随 Q 单调非递减：{summary['ratio_non_decreasing']}。",
        "", "## 结论边界", "",
        "* 这是搜索证据，不是紧性定理；未找到接近界的实例不能证明当前结构有更好上界。",
        "* 若比值不随 Q 增长（max_ratio 远小于 1+ln(Q_max)），说明在当前结构/"
        "搜索范围内未观察到对数紧性。下一步应转向证明该特殊结构比一般子模"
        "集合覆盖更强，而不是继续把随机搜索结果写成常数近似。",
        "* 手工构造的确定性紧例（分层嵌套等）早期尝试均产生比值恒为 1 的退化实例，"
        "不足以作为紧性证据，故未采用。",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
