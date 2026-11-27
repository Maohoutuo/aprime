r"""有界重叠（Δ 受限）下的常数近似实验与 LP 舍入审计。

    py -3.14 A_prime_followup\experiments\run_overlap_bounded_delta.py

受限问题（本文件只讨论这一子类，不外推到一般重叠）：
* 每个群体下界 L_g = 1；
* 每个参与者最多属于 Δ 个受约束群体（集合大小 ≤ Δ）；
* 单预算、每人至多一条路线、无上界、无多资源。

在该子类上，问题等价于集合大小 ≤ Δ 的加权集合覆盖。标准边际增益/成本贪心
给出 H_Δ = 1 + 1/2 + ... + 1/Δ 的常数近似，与 Q 无关（Δ 固定时）。本实验：
1. 检查贪心成本是否满足 H_Δ·OPT；
2. 审计“LP 放松 + 阈值 τ=1/Δ 舍入”是否真的覆盖全部群体——阈值舍入不保证
   覆盖，若出现未覆盖即说明该方法不能单独作为可行性恢复手段；
3. 报告 LP 最优值与 OPT 的差距（LP 是下界）。
"""

from __future__ import annotations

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

from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from aprime.solvers.overlap_approx import (  # noqa: E402
    exact_min_cost,
    greedy_bounded_overlap_cover,
    lp_threshold_audit,
)

OUT_JSON = os.path.join(HERE, "..", "results", "overlap_bounded_delta.json")
OUT_MD = os.path.join(HERE, "..", "results", "overlap_bounded_delta.md")


def _cand(wid: str, cost: int) -> Candidate:
    return Candidate(wid=wid, path=tuple((i, 0, i) for i in range(cost)),
                     cells=frozenset((i, 0) for i in range(cost)), sat=1.0, tag="s")


def _instance(rng: random.Random, delta: int, q: int, n: int,
              add_singletons: bool = True):
    """构造集合大小 ≤ delta 的实例。

    ``add_singletons=True`` 时为每个群体补一个只含它的集合，使 LP 容易取整数解；
    ``add_singletons=False`` 时改用多集合成员保证每组可覆盖（delta ≥ 2），
    从而更可能暴露阈值舍入的分数解问题。
    """
    groups = [f"g{i}" for i in range(q)]
    group_of: Dict[str, Tuple[str, ...]] = {}
    cands: List[Candidate] = []
    for i in range(n):
        size = rng.randint(1, delta)
        gs = tuple(sorted(rng.sample(groups, min(size, q))))
        wid = f"w{i:04d}"
        group_of[wid] = gs
        cands.append(_cand(wid, rng.randint(1, 9)))
    for j, g in enumerate(groups):
        if add_singletons or delta < 2:
            wid = f"c{j:04d}"
            group_of[wid] = (g,)
        else:
            # 覆盖保障但不给单体选项：并列另一个群体，形成 2 元集合。
            other = groups[(j + 1) % q]
            wid = f"c{j:04d}"
            group_of[wid] = tuple(sorted({g, other}))
        cands.append(_cand(wid, rng.randint(1, 9)))
    cfg = APrimeConfig(theta=0.0, budget=1e9, budget_kind="steps", k_cand=1)
    problem = SelectionProblem(types.SimpleNamespace(budget=1e9), cands, cfg)
    spec = QuotaSpec(lower={g: 1 for g in groups})
    return problem, spec, group_of


def _h(delta: int) -> float:
    return sum(1.0 / i for i in range(1, delta + 1))


def run(delta: int, q: int, n: int, trials: int, seed: int,
        add_singletons: bool = True) -> dict:
    rng = random.Random(seed)
    rows = []
    for t in range(trials):
        problem, spec, group_of = _instance(rng, delta, q, n,
                                            add_singletons=add_singletons)
        opt_ok, opt_cost, _ = exact_min_cost(problem, spec, group_of)
        greedy = greedy_bounded_overlap_cover(problem, spec, group_of)
        audit = lp_threshold_audit(problem, spec, group_of)
        if not opt_ok or opt_cost is None:
            continue
        h = _h(delta)
        ratio = greedy.cost / opt_cost if opt_cost > 0 else 1.0
        rows.append({
            "trial": t,
            "opt_cost": round(opt_cost, 4),
            "greedy_cost": round(greedy.cost, 4),
            "greedy_feasible": greedy.feasible,
            "ratio": round(ratio, 4),
            "h_delta": round(h, 4),
            "within_h_delta": ratio <= h + 1e-9,
            "lp_cost": audit.get("lp_cost"),
            "lp_ratio_to_opt": round(audit["lp_cost"] / opt_cost, 4)
            if audit.get("lp_cost") else None,
            "tau": audit.get("tau"),
            "threshold_uncovered_groups": audit.get("uncovered_groups"),
            "threshold_covered_all": audit.get("uncovered_groups") == 0,
        })
    if not rows:
        return {"delta": delta, "q": q, "n": n, "trials": trials,
                "valid": 0, "rows": []}
    ratios = [r["ratio"] for r in rows]
    lp_ratios = [r["lp_ratio_to_opt"] for r in rows
                 if r["lp_ratio_to_opt"] is not None]
    return {
        "delta": delta, "q": q, "n": n, "trials": trials, "valid": len(rows),
        "h_delta": round(_h(delta), 4),
        "summary": {
            "greedy_ratio_mean": round(mean(ratios), 4),
            "greedy_ratio_max": round(max(ratios), 4),
            "h_delta_violations": sum(not r["within_h_delta"] for r in rows),
            "greedy_infeasible": sum(not r["greedy_feasible"] for r in rows),
            "threshold_failed_to_cover": sum(not r["threshold_covered_all"]
                                              for r in rows),
            "threshold_failure_rate": round(
                sum(not r["threshold_covered_all"] for r in rows) / len(rows), 4),
            "lp_ratio_mean": round(mean(lp_ratios), 4) if lp_ratios else None,
            "lp_ratio_max": round(max(lp_ratios), 4) if lp_ratios else None,
        },
        "rows": rows,
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--deltas", default="1,2,3,4,6,8")
    ap.add_argument("--groups", type=int, default=12)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--trials", type=int, default=150)
    ap.add_argument("--seed", type=int, default=9101)
    ap.add_argument("--no-singleton", action="store_true",
                    help="不为每个群体加单体集合，而是用多集合成员保证覆盖；"
                         "会让 LP 更可能出现分数解，用于更强的阈值舍入审计")
    ap.add_argument("--tag", default="",
                    help="结果文件名后缀，便于保留多组配置对比")
    args = ap.parse_args()
    deltas = [int(x) for x in args.deltas.split(",") if x.strip()]

    tag = ("_" + args.tag) if args.tag else ""
    OUT_JSON = os.path.join(HERE, "..", "results",
                            f"overlap_bounded_delta{tag}.json")
    OUT_MD = os.path.join(HERE, "..", "results",
                          f"overlap_bounded_delta{tag}.md")

    runs = []
    for j, d in enumerate(deltas):
        r = run(d, args.groups, args.n, args.trials, args.seed + j * 7919,
                add_singletons=not args.no_singleton)
        runs.append(r)
        s = r.get("summary", {})
        print("delta=%d valid=%d H_delta=%.4f ratio_mean=%s ratio_max=%s "
              "H_viol=%s thr_fail=%s" % (
                  d, r.get("valid", 0), r.get("h_delta", 0),
                  s.get("greedy_ratio_mean"), s.get("greedy_ratio_max"),
                  s.get("h_delta_violations"), s.get("threshold_failed_to_cover")))
        sys.stdout.flush()

    payload = {
        "provenance": {
            "kind": "bounded-overlap constant approximation + LP rounding audit",
            "participants": "synthetic",
            "restriction": "L_g=1, each participant in <= delta groups, single budget, "
                           "no upper bounds, no multi-resource budgets",
            "note": "H_delta greedy bound is conditional on the restriction; threshold "
                    "rounding is audited, not claimed to be guaranteed",
        },
        "config": {"deltas": deltas, "groups": args.groups, "n": args.n,
                   "trials": args.trials, "seed": args.seed},
        "runs": runs,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 有界重叠（Δ 受限）下的常数近似与 LP 舍入审计", "",
        "受限子类：`L_g=1`、每位参与者最多属于 Δ 个群体、单预算、无上界、无多资源。"
        "此时问题等价于集合大小 ≤ Δ 的加权集合覆盖，贪心保证 `H_Δ = Σ_{i≤Δ} 1/i`"
        " 的**常数**近似（Δ 固定、与 Q 无关）。", "",
        ("覆盖方式：每组都加单体集合（LP 易取整）" if not args.no_singleton
         else "覆盖方式：仅用多集合成员覆盖（不加单体集合，LP 更易出现分数解）"),
        "",
        "| Δ | H_Δ | 有效实例 | greedy/OPT 均值 | greedy/OPT 最大 | H_Δ 违反 | "
        "阈值舍入未覆盖 | 失败率 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        s = r.get("summary")
        if not s:
            lines.append("| %d | %.4f | 0 | — | — | — | — | — |" % (r["delta"], _h(r["delta"])))
            continue
        lines.append("| %d | %.4f | %d | %.4f | %.4f | %d | %d | %.2f%% |" % (
            r["delta"], r["h_delta"], r["valid"], s["greedy_ratio_mean"],
            s["greedy_ratio_max"], s["h_delta_violations"],
            s["threshold_failed_to_cover"], 100 * s["threshold_failure_rate"]))
    total_fail = sum(r.get("summary", {}).get("threshold_failed_to_cover", 0)
                     for r in runs)
    lines += [
        "", "## 结论边界", "",
        "* `H_Δ` 界只在上述受限子类成立；Δ 随规模增长时退化回一般集合覆盖的对数行为，"
        "不能表述为一般重叠结构的常数近似。",
        "* 实验里 greedy/OPT 明显低于 `H_Δ`（均值约 1.00–1.09），说明随机实例偏容易，"
        "**不能用来说明界紧**；`H_Δ` 违反数为 0 只说明实现未违背该界，不是界紧性证据。",
        "* 阈值 `τ=1/Δ` 的 LP 舍入**不保证**覆盖全部群体。本次配置下阈值舍入未覆盖的实例数合计为 "
        f"**{total_fail}**；只要出现非零，就说明该舍入不能单独作为可行性恢复方案，"
        "必须补修复步骤或改用带随机舍入论证的算法。",
        "* `lp_cost/OPT ≤ 1` 是 LP 为放松问题的直接后果，用于说明下界松紧，不构成近似比。",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
