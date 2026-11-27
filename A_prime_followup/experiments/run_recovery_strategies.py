# -*- coding: utf-8 -*-
"""三种恢复策略的代价比较（研究路线 §7-E「待补做：比较增加预算、降低阈值、
放宽群体下界三种恢复策略的代价」）。

    py -3.14 experiments\run_recovery_strategies.py --n 10 --theta 0.6,0.9 --tiers 0.5,0.7

对每个**不可行**格子，分别求三个单维度最小松弛，并回答：

1. **哪一维能救回来**：加预算 / 降阈值 / 削配额，各自能恢复多大比例的不可行实例；
2. **要动多少**：各维度的最小松弛量（预算增量、阈值降幅、名额削减数）；
3. **恢复后的代价**：按该松弛改完后，在**仍满足配额**的硬下界方案上能拿到多少覆盖。

关键点：三种松弛常常**不是都可用**。若瓶颈是"合法人数凑不齐各组下界"，
加再多预算也无法满足配额（`min_budget_increase` 会返回 `infeasible:quota`），
降阈值到最低也可能仍然凑不齐——此时只有削配额能恢复。反之若瓶颈是预算，
削配额就不管用。这个"哪一维可用"的分布本身就是论文要报的结果。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))
sys.path.insert(0, _HERE)

import aprime  # noqa: F401,E402
from aprime import groups as G  # noqa: E402
from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.availability import require_available  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.provenance import stamp  # noqa: E402
from aprime.quota import QuotaSpec  # noqa: E402
from aprime.solvers.greedy import solve  # noqa: E402
from mapus.data.instances import make_mapus_instance  # noqa: E402

from run_pareto_quota import hard_floors, need_cost, quota_greedy  # noqa: E402


def _cov(prob, spec, group_of, target_k: int) -> Optional[float]:
    """按给定规格求硬下界方案；规格不可行时返回 None（不返回 0，避免误读）。"""
    _sel, info = quota_greedy(prob, spec, group_of, max_k=target_k)
    return info["coverage"] if info.get("floor_ok") else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="tdrive_small")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--target-k", type=int, default=12)
    ap.add_argument("--theta", default="0.6,0.9",
                    help="偏紧的 θ 档，用于制造不可行实例")
    ap.add_argument("--tiers", default="0.5,0.7,1.0",
                    help="相对 κ=1 下界最低成本的预算倍率")
    ap.add_argument("--source", default="tdrive")
    ap.add_argument("--urban", choices=["osm", "synthetic"], default="osm")
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()
    require_available("E1.1")
    thetas = [float(x) for x in args.theta.split(",") if x.strip()]
    tiers = [float(x) for x in args.tiers.split(",") if x.strip()]

    rows: List[dict] = []
    for i in range(args.n):
        inst = make_mapus_instance(args.setting, i, source=args.source,
                                   urban_source=args.urban)
        cands = build_candidates(inst, k=args.k, seed=411 + i)
        for theta in thetas:
            base = make_problem(inst, cands,
                                APrimeConfig(theta=theta, k_cand=args.k,
                                             budget=1e12, budget_kind="steps"))
            group_of = G.capability_groups(base, scheme="value")
            floors_full = hard_floors(base, group_of, args.target_k, 1.0)
            need = need_cost(base, group_of, floors_full)
            default_budget = make_problem(
                inst, cands, APrimeConfig(theta=theta, k_cand=args.k)).budget
            for tier in tiers:
                budget = need * tier if need > 0 else default_budget
                prob = make_problem(inst, cands,
                                    APrimeConfig(theta=theta, k_cand=args.k,
                                                 budget=budget, budget_kind="steps"))
                spec = QuotaSpec(lower=floors_full)
                t0 = time.perf_counter()
                diag = D.diagnose(prob, spec, group_of, explain=True)
                diag_t = time.perf_counter() - t0
                rec = {
                    "instance": i, "theta": theta, "tier": tier,
                    "budget": round(float(prob.budget), 3),
                    "need": round(need, 3),
                    "n_eligible": len(prob.eligible),
                    "feasible": bool(diag.feasible),
                    "reasons": [r.get("kind") for r in (diag.reasons or [])],
                    "diag_time": round(diag_t, 4),
                    "provenance": stamp({}, instance=inst).get("provenance"),
                }
                if diag.feasible:
                    # 可行格不是本实验对象，但记录覆盖作为参照
                    rec["coverage_feasible"] = _cov(prob, spec, group_of, args.target_k)
                    rec["strategy"] = None
                    rows.append(rec)
                    continue

                relax = diag.relaxations or {}
                budget_r = relax.get("budget") or {}
                thr_r = relax.get("threshold") or {}
                quo_r = relax.get("quota") or {}

                # --- 策略 1：加预算 ---
                inc = budget_r.get("increase")
                if budget_r.get("status") == "ok" and inc is not None:
                    prob_b = make_problem(
                        inst, cands,
                        APrimeConfig(theta=theta, k_cand=args.k,
                                     budget=float(prob.budget) + float(inc),
                                     budget_kind="steps"))
                    diag_b = D.diagnose(prob_b, spec, group_of, explain=False)
                    rec["budget_available"] = True
                    rec["budget_increase"] = round(float(inc), 4)
                    rec["budget_increase_pct"] = round(float(inc) / float(prob.budget) * 100, 2)
                    rec["budget_verified_feasible"] = bool(diag_b.feasible)
                    rec["budget_coverage"] = _cov(prob_b, spec, group_of, args.target_k)
                else:
                    rec["budget_available"] = False
                    rec["budget_status"] = budget_r.get("status")

                # --- 策略 2：降阈值 ---
                drop = thr_r.get("increase")
                if thr_r.get("status") == "ok" and drop:
                    new_theta = max(0.0, float(theta) - float(drop))
                    prob_t = make_problem(
                        inst, cands,
                        APrimeConfig(theta=new_theta, k_cand=args.k,
                                     budget=budget, budget_kind="steps"))
                    group_of_t = G.capability_groups(prob_t, scheme="value")
                    diag_t2 = D.diagnose(prob_t, spec, group_of_t, explain=False)
                    rec["threshold_available"] = True
                    rec["threshold_drop"] = round(float(drop), 4)
                    rec["threshold_new"] = round(new_theta, 4)
                    rec["threshold_verified_feasible"] = bool(diag_t2.feasible)
                    rec["threshold_coverage"] = _cov(prob_t, spec, group_of_t,
                                                     args.target_k)
                else:
                    rec["threshold_available"] = False
                    rec["threshold_status"] = thr_r.get("status")

                # --- 策略 3：削配额 ---
                red = quo_r.get("reduction_by_group") or {}
                if quo_r.get("status") == "ok" and red:
                    spec_q = QuotaSpec(
                        lower={g: max(0, spec.lower_of(g) - int(red.get(g, 0)))
                               for g in spec.groups})
                    diag_q = D.diagnose(prob, spec_q, group_of, explain=False)
                    rec["quota_available"] = True
                    rec["quota_reduction"] = int(sum(red.values()))
                    rec["quota_by_group"] = {k: int(v) for k, v in red.items()}
                    rec["quota_verified_feasible"] = bool(diag_q.feasible)
                    rec["quota_coverage"] = _cov(prob, spec_q, group_of, args.target_k)
                else:
                    rec["quota_available"] = False
                    rec["quota_status"] = quo_r.get("status")

                # 记录哪几维可用（这是本实验的核心分布）
                rec["n_strategies_available"] = sum(
                    bool(rec.get(k)) for k in
                    ("budget_available", "threshold_available", "quota_available"))
                rows.append(rec)

    infeasible = [r for r in rows if not r["feasible"]]
    feasible = [r for r in rows if r["feasible"]]

    def rate(part, key):
        return sum(1 for r in part if r.get(key)) / len(part) if part else None

    def mean_ok(part, key):
        vals = [r[key] for r in part if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    summary = {
        "n_cells": len(rows),
        "n_feasible": len(feasible),
        "n_infeasible": len(infeasible),
        "feasible_rate": round(len(feasible) / len(rows), 4) if rows else None,
        "budget_available_rate": rate(infeasible, "budget_available"),
        "threshold_available_rate": rate(infeasible, "threshold_available"),
        "quota_available_rate": rate(infeasible, "quota_available"),
        "any_strategy_rate": rate(infeasible, "n_strategies_available"),
        "no_strategy_rate": (sum(1 for r in infeasible if r.get("n_strategies_available") == 0)
                             / len(infeasible) if infeasible else None),
        "budget_increase_pct_mean": mean_ok(infeasible, "budget_increase_pct"),
        "threshold_drop_mean": mean_ok(infeasible, "threshold_drop"),
        "quota_reduction_mean": mean_ok(infeasible, "quota_reduction"),
        "budget_coverage_mean": mean_ok(infeasible, "budget_coverage"),
        "threshold_coverage_mean": mean_ok(infeasible, "threshold_coverage"),
        "quota_coverage_mean": mean_ok(infeasible, "quota_coverage"),
        "reason_kinds": {},
        "verified_budget": sum(1 for r in infeasible if r.get("budget_verified_feasible")),
        "verified_threshold": sum(1 for r in infeasible if r.get("threshold_verified_feasible")),
        "verified_quota": sum(1 for r in infeasible if r.get("quota_verified_feasible")),
    }
    for r in infeasible:
        for kind in r["reasons"]:
            summary["reason_kinds"][kind] = summary["reason_kinds"].get(kind, 0) + 1

    # 按 (theta, tier) 分组，看不同压力下的可用性分布
    by_cell = []
    for theta in thetas:
        for tier in tiers:
            part = [r for r in rows if r["theta"] == theta and r["tier"] == tier]
            if not part:
                continue
            inf = [r for r in part if not r["feasible"]]
            by_cell.append({
                "theta": theta, "tier": tier, "n": len(part),
                "n_infeasible": len(inf),
                "budget_available_rate": rate(inf, "budget_available"),
                "threshold_available_rate": rate(inf, "threshold_available"),
                "quota_available_rate": rate(inf, "quota_available"),
                "budget_increase_pct_mean": mean_ok(inf, "budget_increase_pct"),
                "threshold_drop_mean": mean_ok(inf, "threshold_drop"),
                "quota_reduction_mean": mean_ok(inf, "quota_reduction"),
            })

    os.makedirs(args.out_dir, exist_ok=True)
    stem_name = ("recovery_strategies_tdrive" if args.source == "tdrive"
                 else f"recovery_strategies_{args.source}")
    stem = os.path.join(args.out_dir, stem_name)
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "by_cell": by_cell, "rows": rows},
                  fh, ensure_ascii=False, indent=2)

    def _r(v, d=4):
        return None if v is None else round(v, d)

    lines = [
        f"# 三种恢复策略的代价比较（source=`{args.source}`）", "",
        f"实例 {args.n}，θ∈{thetas}，预算倍率 {tiers}（1.0 = 恰好满足 κ=1 下界最低成本），"
        f"候选 k={args.k}，target_k={args.target_k}。", "",
        "## 总体", "",
        f"* 总格数 **{summary['n_cells']}**：可行 {summary['n_feasible']}，"
        f"不可行 **{summary['n_infeasible']}**（可行率 {_r(summary['feasible_rate'], 3)}）",
        f"* 不可行格中，**单维度**可恢复比例：加预算 "
        f"**{_r(summary['budget_available_rate'], 3)}**、降阈值 "
        f"**{_r(summary['threshold_available_rate'], 3)}**、削配额 "
        f"**{_r(summary['quota_available_rate'], 3)}**",
        f"* 至少一维可恢复：**{_r(summary['any_strategy_rate'], 3)}**；"
        f"三维都救不回来：**{_r(summary['no_strategy_rate'], 3)}**",
        f"* 恢复后经 `diagnose` 复核确为可行的格数：预算 "
        f"{summary['verified_budget']}、阈值 {summary['verified_threshold']}、"
        f"配额 {summary['verified_quota']}",
        "", "## 代价对比（核心）", "",
        "| 恢复策略 | 可用率 | 平均松弛量 | 恢复后覆盖（硬下界方案） |",
        "|---|---:|---:|---:|",
        f"| 加预算 | {_r(summary['budget_available_rate'], 3)} | "
        f"+{_r(summary['budget_increase_pct_mean'], 1)}% 预算 | "
        f"{_r(summary['budget_coverage_mean'], 2)} |",
        f"| 降阈值 | {_r(summary['threshold_available_rate'], 3)} | "
        f"θ −{_r(summary['threshold_drop_mean'], 3)} | "
        f"{_r(summary['threshold_coverage_mean'], 2)} |",
        f"| 削配额 | {_r(summary['quota_available_rate'], 3)} | "
        f"−{_r(summary['quota_reduction_mean'], 2)} 个名额 | "
        f"{_r(summary['quota_coverage_mean'], 2)} |",
        "",
        "**这张表的读法是“可用性 vs 代价”的不对称**：若削配额可用率接近 1.0 但恢复后"
        "覆盖远低于加预算路径，说明「削配额」是**万能但昂贵**的恢复手段，"
        "而「加预算」虽常不可用、一旦可用却能保住覆盖。论文应据此说明"
        "恢复策略不能只看\"能不能救\"，还要看\"救回来还剩多少覆盖\"。",
        "", "## 分组（θ × 预算倍率）", "",
        "| θ | 倍率 | 格数 | 不可行 | 可加预算 | 可降阈值 | 可削配额 | "
        "平均预算增量(%) | 平均阈值降幅 | 平均名额削减 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in by_cell:
        def fmt(v, digits=3):
            return "—" if v is None else f"{v:.{digits}f}"
        lines.append(
            f"| {s['theta']:.1f} | {s['tier']:.1f} | {s['n']} | {s['n_infeasible']} | "
            f"{fmt(s['budget_available_rate'], 2)} | "
            f"{fmt(s['threshold_available_rate'], 2)} | "
            f"{fmt(s['quota_available_rate'], 2)} | "
            f"{fmt(s['budget_increase_pct_mean'], 1)} | "
            f"{fmt(s['threshold_drop_mean'])} | "
            f"{fmt(s['quota_reduction_mean'], 2)} |")
    lines += [
        "", "## 冲突类型分布", "",
        "各类冲突原因出现次数（一格可有多条）：", "",
        "| 冲突类型 | 次数 |", "|---|---:|",
    ]
    for kind, cnt in sorted(summary["reason_kinds"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{kind}` | {cnt} |")
    lines += [
        "", "## 读法", "",
        "* **可用性分布才是主结果**：三种松弛并不总是都可用。若某格加预算被标为"
        "`infeasible:quota`，说明配额在该阈值下**用多少预算都买不起**，"
        "此时只有削配额或降阈值能恢复；反之预算不足时削配额也不解决覆盖损失；",
        "* **本表只覆盖“单维度”松弛**：加预算、降阈值、削配额各自单独实施。"
        "「同时调两维」（如预算+阈值一并放宽）不在本实验范围内——"
        "因此 `threshold_available_rate=0` 只说明**单独降阈值**救不回来，"
        "不等于\"降阈值毫无用处\"，论文引用时必须带上「单维度」限定；",
        "* **恢复后的覆盖只在规格真的可行时给出**：规格不可行的格覆盖记为空，"
        "不记 0——把\"没有可行方案\"写成\"覆盖为 0\"会伪造算法性能对比；",
        "* 所有\"是否可恢复\"的判定都由 `diagnose` 在改后规格上**复核**过，"
        "`verified_*` 计数即复核通过的格数，不是仅凭松弛量推断。",
        "",
        f"真实轨迹来源 `{args.source}`；城市属性 `{args.urban}`；偏好恒合成——"
        "三层来源见各格 `provenance`。",
    ]
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print(json.dumps(summary, ensure_ascii=False)[:1500])
    print("wrote", stem + ".json")
    print("wrote", stem + ".md")


if __name__ == "__main__":
    main()
