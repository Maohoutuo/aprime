r"""Real-trajectory-derived overlapping groups experiment (direction A).

    py -3.14 A_prime_followup\experiments\run_overlap_real.py

Participants come from T-Drive real trajectories. Overlap labels are capability tier ×
spatial east/west, one unit lower bound per group. Preferences are synthetic.
* capability：合法候选路线数分档（tight/two/ample）；
* region：该参与者合法候选路线空间位置的平均 x 坐标落在网格西/东半区。

因此一个人同时属于一个 capability 组和一个 region 组。偏好满意度仍是
合成模型产生的，城市网格由真实轨迹映射；实验不能解释成真实用户偏好调查。

每组下界取 1，exact minimum cost 用 MILP；对每个 instance 把预算设为 OPT，
检验 greedy 是否产生预算假阴性。
"""

from __future__ import annotations

import json
import os
import sys
from statistics import mean
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))

from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.dense import make_dense_instance  # noqa: E402
from aprime.groups import capability_groups  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from aprime.solvers.overlap_approx import (  # noqa: E402
    exact_min_cost,
    greedy_overlap_cover,
)

OUT_JSON = os.path.join(HERE, "..", "results", "overlap_real.json")
OUT_MD = os.path.join(HERE, "..", "results", "overlap_real.md")

DATASET = "tdrive"
SCALE = "small"
N_WORKERS = 60
K = 12
THETAS = (0.3, 0.6)
INSTANCES = 5
GRID_SIZE = 32


def run_one(theta: float, idx: int) -> dict:
    inst = make_dense_instance(dataset=DATASET, scale=SCALE, n_workers=N_WORKERS,
                               source="tdrive", index=idx)
    cands = build_candidates(inst, k=K, seed=5000 + idx)
    problem = make_problem(inst, cands,
                           APrimeConfig(theta=theta, k_cand=K,
                                        budget=1e9, budget_kind="steps"))
    capability = capability_groups(problem, scheme="value")
    eligible = problem.eligible

    by_worker = {}
    for c in eligible:
        by_worker.setdefault(c.wid, []).append(c)
    group_of: Dict[str, tuple] = {}
    for wid, routes in by_worker.items():
        cap = capability.get(wid)
        if cap is None:
            continue
        xs = [x for c in routes for x, _ in c.cells]
        mean_x = sum(xs) / len(xs) if xs else (GRID_SIZE - 1) / 2
        region = "west" if mean_x < (GRID_SIZE - 1) / 2 else "east"
        group_of[wid] = (f"cap:{cap}", f"region:{region}")

    groups = sorted({g for memberships in group_of.values() for g in memberships})
    lower = {g: 1 for g in groups}
    spec = QuotaSpec(lower=lower)
    exact_ok, opt_cost, opt_wids = exact_min_cost(problem, spec, group_of)
    greedy = greedy_overlap_cover(problem, spec, group_of)

    problem.cfg.budget = float(opt_cost) if opt_cost is not None else 0.0
    greedy_at_opt_budget = greedy_overlap_cover(problem, spec, group_of)
    return {
        "theta": theta, "instance": idx, "dataset": DATASET,
        "scale": SCALE, "n_workers": len(group_of),
        "n_groups": len(groups), "groups": groups,
        "lower": lower, "exact_feasible": exact_ok,
        "opt_cost": opt_cost, "opt_wids": opt_wids,
        "greedy_cost": round(greedy.cost, 4),
        "greedy_ratio": round(greedy.cost / opt_cost, 4)
        if exact_ok and opt_cost else None,
        "greedy_feasible_at_opt_budget": greedy_at_opt_budget.feasible,
        "budget_false_negative": exact_ok and not greedy_at_opt_budget.feasible,
        "greedy_selected": [c.wid for c in greedy.selected],
        "provenance": "real T-Drive trajectories; synthetic preference scores; capability x spatial-half overlapping groups",
    }


def main() -> int:
    rows: List[dict] = []
    for theta in THETAS:
        for idx in range(INSTANCES):
            try:
                row = run_one(theta, idx)
                rows.append(row)
                print("theta=%.2f idx=%d workers=%d groups=%d opt=%s greedy=%s fn=%s" % (
                    theta, idx, row["n_workers"], row["n_groups"], row["opt_cost"],
                    row["greedy_cost"], row["budget_false_negative"]))
            except Exception as exc:  # noqa: BLE001
                rows.append({"theta": theta, "instance": idx, "error": repr(exc)})
            sys.stdout.flush()

    valid = [r for r in rows if "error" not in r and r["exact_feasible"]]
    ratios = [r["greedy_ratio"] for r in valid if r["greedy_ratio"] is not None]
    payload = {
        "provenance": {
            "kind": "real trajectory derived overlap experiment",
            "trajectory": "T-Drive real GPS trajectories",
            "preferences": "synthetic",
            "grouping": "capability eligibility tier x spatial east/west from candidate cells",
            "note": "overlapping group quotas, exact min cost by MILP; budget set to OPT",
        },
        "config": {"dataset": DATASET, "scale": SCALE, "n_workers": N_WORKERS,
                   "k": K, "thetas": list(THETAS), "instances": INSTANCES},
        "summary": {
            "n_valid": len(valid),
            "greedy_budget_false_negatives": sum(r["budget_false_negative"] for r in valid),
            "false_negative_rate": round(sum(r["budget_false_negative"] for r in valid)
                                          / len(valid), 4) if valid else None,
            "ratio_mean": round(mean(ratios), 4) if ratios else None,
            "ratio_max": round(max(ratios), 4) if ratios else None,
        },
        "rows": rows,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    s = payload["summary"]
    lines = [
        "# Real-trajectory-derived overlapping groups experiment (direction A)", "",
        "Participant trajectories come from T-Drive; preferences are synthetic. Overlap labels"
        " are capability tier × spatial east/west, one unit lower bound per group."
        " Budget is set to exact MILP OPT to check greedy budget false negatives.", "",
        "| valid instances | greedy budget false negatives | false-negative rate | greedy/OPT mean | greedy/OPT max |",
        "|---:|---:|---:|---:|---:|",
        f"| {s['n_valid']} | {s['greedy_budget_false_negatives']} | "
        f"{s['false_negative_rate']} | {s['ratio_mean']} | {s['ratio_max']} |", "",
        "## Scope limitation", "",
        "* Real part: GPS trajectories from T-Drive. Satisfaction/preferences are synthetic.",
        "* Spatial east/west split is a geometric partition of candidate cells, not a social"
        " or administrative group.",
        "* Results apply to this trajectory dataset and this grouping definition only; they"
        " do not generalize to real preference fairness.",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
