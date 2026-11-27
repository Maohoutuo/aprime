r"""Fixed-budget boundary experiment for overlapping-quota greedy (direction A).

    py -3.14 A_prime_followup\experiments\run_overlap_budget_boundary.py

Unlike the high-budget cover experiment, this one sets the budget to the exact
minimum cost OPT for every instance. If greedy cost exceeds OPT, greedy reports
"infeasible" on a budget-feasible instance: a fixed-budget false negative. This is
the decisive test that the submodular-cover bound does not imply budget completeness.

It also checks that greedy/OPT <= 1+ln(Q) on these instances, as a sanity check of
the implemented greedy against the standard submodular set-cover bound.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import types
from statistics import mean
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))

from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from aprime.solvers.overlap_approx import (  # noqa: E402
    exact_min_cost,
    greedy_overlap_cover,
)

OUT_JSON = os.path.join(HERE, "..", "results", "overlap_budget_boundary.json")
OUT_MD = os.path.join(HERE, "..", "results", "overlap_budget_boundary.md")


def _candidate(wid: str, cost: int, tag: str) -> Candidate:
    return Candidate(wid=wid, path=tuple((i, 0, i) for i in range(cost)),
                     cells=frozenset((i, 0) for i in range(cost)), sat=1.0,
                     tag=tag)


def _instance(rng: random.Random, n: int, g: int, p: float):
    labels = tuple(f"g{i}" for i in range(g))
    group_of: Dict[str, object] = {}
    cands: List[Candidate] = []
    for i in range(n):
        wid = f"w{i:03d}"
        gs = tuple(labels[j] for j in range(g) if rng.random() < p)
        if not gs:
            gs = (rng.choice(labels),)
        group_of[wid] = gs
        for k in range(rng.randint(1, 3)):
            cands.append(_candidate(wid, rng.randint(1, 12), f"r{k}"))
    lower = {label: rng.randint(1, max(1, n // (2 * g))) for label in labels}
    cfg = APrimeConfig(theta=0.0, budget=float(n * 20),
                       budget_kind="steps", k_cand=3)
    problem = SelectionProblem(types.SimpleNamespace(budget=float(n * 20)), cands, cfg)
    return problem, QuotaSpec(lower=lower), group_of


def run(seed: int, instances: int, n: int, g: int, overlap_prob: float) -> dict:
    rng = random.Random(seed)
    rows = []
    for i in range(instances):
        problem, spec, group_of = _instance(rng, n, g, overlap_prob)
        opt_ok, opt_cost, opt_wids = exact_min_cost(problem, spec, group_of)
        greedy = greedy_overlap_cover(problem, spec, group_of)
        if not opt_ok:
            rows.append({"instance": i, "exact_feasible": False,
                         "greedy_feasible": greedy.feasible,
                         "greedy_cost": round(greedy.cost, 4),
                         "reason": "quota-uncoverable"})
            continue

        # At B=OPT, exact is feasible by construction; greedy may be false negative.
        problem.cfg.budget = float(opt_cost)
        greedy_at_opt_budget = greedy_overlap_cover(problem, spec, group_of)
        q = sum(spec.lower.values())
        bound = 1.0 + math.log(max(1, q))
        ratio = greedy.cost / opt_cost if opt_cost > 0 else 1.0
        rows.append({
            "instance": i, "n": n, "groups": g, "overlap_prob": overlap_prob,
            "lower": spec.lower, "exact_feasible": True,
            "opt_cost": round(opt_cost, 4), "opt_selected": opt_wids,
            "greedy_cost": round(greedy.cost, 4),
            "greedy_ratio": round(ratio, 4), "Q": q,
            "log_bound": round(bound, 4),
            "bound_holds": ratio <= bound + 1e-9,
            "greedy_feasible_at_opt_budget": greedy_at_opt_budget.feasible,
            "budget_false_negative": not greedy_at_opt_budget.feasible,
            "greedy_deficits_at_opt_budget": greedy_at_opt_budget.deficits,
            "provenance": "synthetic overlapping memberships and route costs",
        })

    feasible = [r for r in rows if r.get("exact_feasible")]
    ratios = [r["greedy_ratio"] for r in feasible]
    return {
        "config": {"seed": seed, "instances": instances, "n": n,
                   "groups": g, "overlap_prob": overlap_prob},
        "summary": {
            "total": len(rows), "exact_feasible": len(feasible),
            "budget_false_negative": sum(r.get("budget_false_negative", False)
                                          for r in feasible),
            "budget_false_negative_rate": round(
                sum(r.get("budget_false_negative", False) for r in feasible)
                / len(feasible), 4) if feasible else 0.0,
            "bound_violations": sum(not r["bound_holds"] for r in feasible),
            "ratio_mean": round(mean(ratios), 4) if ratios else None,
            "ratio_max": round(max(ratios), 4) if ratios else None,
        },
        "rows": rows,
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--instances", type=int, default=500)
    ap.add_argument("--n", type=int, default=14)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--overlap-prob", type=float, default=0.45)
    ap.add_argument("--suite", action="store_true",
                    help="run the three preregistered configurations")
    args = ap.parse_args()
    if args.suite:
        configs = [(202, 300, 14, 4, 0.45),
                   (301, 400, 12, 6, 0.35),
                   (402, 250, 18, 8, 0.25)]
        runs = [run(*cfg) for cfg in configs]
        rows = [r for out_i in runs for r in out_i["rows"]]
        feasible = [r for r in rows if r.get("exact_feasible")]
        ratios = [r["greedy_ratio"] for r in feasible]
        out = {
            "config": {"suite": True, "runs": [x["config"] for x in runs]},
            "summary": {
                "total": len(rows), "exact_feasible": len(feasible),
                "budget_false_negative": sum(r.get("budget_false_negative", False)
                                              for r in feasible),
                "budget_false_negative_rate": round(
                    sum(r.get("budget_false_negative", False) for r in feasible)
                    / len(feasible), 4) if feasible else 0.0,
                "bound_violations": sum(not r["bound_holds"] for r in feasible),
                "ratio_mean": round(mean(ratios), 4) if ratios else None,
                "ratio_max": round(max(ratios), 4) if ratios else None,
            },
            "runs": runs, "rows": rows,
        }
    else:
        out = run(args.seed, args.instances, args.n, args.groups, args.overlap_prob)
    out["provenance"] = {
        "kind": "fixed-budget overlap greedy boundary",
        "participants": "synthetic",
        "note": "budget is set to exact minimum-cost OPT per instance;"
                "a greedy false negative means OPT <= budget < greedy cost",
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    s = out["summary"]
    lines = [
        "# Fixed-budget boundary for overlapping-quota greedy (direction A)", "",
        "For every exact-feasible instance, the budget is set to the exact minimum-cost OPT."
        " If greedy cost exceeds OPT, greedy calls a budget-feasible instance infeasible:"
        " a fixed-budget false negative.", "",
    ]
    if "runs" in out:
        lines += [
            "| n | groups | overlap | instances | exact feasible | false negatives | "
            "false-negative rate | ratio mean | ratio max | bound violations |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for x in out["runs"]:
            cs, ss = x["config"], x["summary"]
            lines.append("| %d | %d | %.2f | %d | %d | %d | %.2f%% | %.4f | %.4f | %d |" % (
                cs["n"], cs["groups"], cs["overlap_prob"], cs["instances"],
                ss["exact_feasible"], ss["budget_false_negative"],
                100 * ss["budget_false_negative_rate"], ss["ratio_mean"],
                ss["ratio_max"], ss["bound_violations"]))
        lines += [
            f"| **all** | — | — | {s['total']} | {s['exact_feasible']} | "
            f"{s['budget_false_negative']} | {100*s['budget_false_negative_rate']:.2f}% | "
            f"{s['ratio_mean']} | {s['ratio_max']} | {s['bound_violations']} |", "",
        ]
    else:
        lines += [
            "| instances | exact feasible | greedy false negatives | false-negative rate | "
            "ratio mean | ratio max | bound violations |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            f"| {s['total']} | {s['exact_feasible']} | {s['budget_false_negative']} | "
            f"{s['budget_false_negative_rate']:.2%} | {s['ratio_mean']} | "
            f"{s['ratio_max']} | {s['bound_violations']} |", "",
        ]
    lines += [
        "## Conclusion", "",
        "* An exact-feasible instance with greedy cost > OPT proves greedy is an approximate"
        " solver, not a complete fixed-budget feasibility checker.",
        "* Bound violations = 0 is required for the implementation to respect the"
        " `1+ln(Q)` submodular set-cover bound on these instances.",
        "* Backend should use exact/MILP for feasibility, and greedy only as a constructive"
        " scheme or an approximate-cost heuristic.",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
