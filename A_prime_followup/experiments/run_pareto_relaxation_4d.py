# -*- coding: utf-8 -*-
r"""帕雷托最小松弛证书：4 维扩展（archive-v2 扩展，加入参与者池维度）。

    py -3.14 A_prime_followup\experiments\run_pareto_relaxation_4d.py

在原 3 维（预算 / 阈值 / 下界）基础上加入第 4 个真正正交的松弛维度：

| 维度 | 松弛含义 | 倍数定义 | 决策语义 |
|---|---|---|---|
| 预算 | 预算需要扩大多少倍 | 新预算 / 原预算 | 加钱 |
| 阈值 | 满意度阈值需要放宽多少 | 原 θ / 新 θ | 降要求 |
| 下界 | 各组下界需要削减多少 | 原下界 / 新下界 | 减名额 |
| **参与者池** | 参与者总数需要扩大多少 | 新 n_workers / 原 n_workers | 招募更多人（固定预算与约束） |

前三维改**约束**，第四维改**可行域参与者规模**（招募更多人 → 增加合法
参与者总数，可能满足 headcount 或引入更便宜路线），因此语义上正交。

口径与原脚本一致：划分结构（`scheme=value`）、`closed_form_feasible` 精确判定、
偏好合成、T-Drive 真实轨迹。参与者池维度在**固定原预算 budget0 与原下界**下二分，保持其他
维度不变，只增加参与者数量，检验"招募更多人"能否独立修复不可行。

输出：A_prime_followup/results/pareto_relaxation_4d.{json,md}
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))

from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.dense import make_dense_instance  # noqa: E402
from aprime.groups import capability_groups, group_shares  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.quota import (  # noqa: E402
    QuotaSpec,
    closed_form_feasible,
    eligible_cost_map,
    proportional_floors,
)

OUT_JSON = os.path.join(HERE, "..", "results", "pareto_relaxation_4d.json")
OUT_MD = os.path.join(HERE, "..", "results", "pareto_relaxation_4d.md")

DATASET = "tdrive"
SCALE = "small"
N_WORKERS = 24
THETAS = (0.3, 0.6)
INSTANCES = (0, 1, 2)
K = 12
BISECT_HI = 8.0
BISECT_ITERS = 30

# (标签, 下界倍数, 预算档位)
SETTINGS = (
    ("A_budget_bound", 1.5, 0.6),
    ("B_headcount_bound", 3.0, 1.0),
)


def _need_cost(problem, group_of: Dict[str, str], floors: Dict[str, int]) -> float:
    costs = eligible_cost_map(problem)
    total = 0.0
    for g, L in floors.items():
        if L <= 0:
            continue
        pool = sorted(costs[w] for w in costs if group_of.get(w) == g)
        total += float(sum(pool[:L]))
    return total


def _check(prob, floors: Dict[str, int]) -> Tuple[bool, str]:
    ok, reason = closed_form_feasible(prob, QuotaSpec(lower=floors))
    return bool(ok), str(reason)


def _make(inst, cands, theta: float, budget: float):
    return make_problem(inst, cands, APrimeConfig(theta=theta, k_cand=K,
                                                  budget=max(1.0, budget),
                                                  budget_kind="steps"))


def _bisect_budget(inst, cands, theta, floors, budget0: float) -> Tuple[float, bool]:
    lo, hi = 1.0, BISECT_HI
    ok_hi, _ = _check(_make(inst, cands, theta, budget0 * hi), floors)
    if not ok_hi:
        return float("inf"), False
    for _ in range(BISECT_ITERS):
        mid = (lo + hi) / 2
        if _check(_make(inst, cands, theta, budget0 * mid), floors)[0]:
            hi = mid
        else:
            lo = mid
    return hi, True


def _bisect_theta(inst, cands, theta, floors, budget0: float) -> Tuple[float, bool]:
    lo, hi = 1.0, BISECT_HI
    if not _check(_make(inst, cands, theta / hi, budget0), floors)[0]:
        return float("inf"), False
    for _ in range(BISECT_ITERS):
        mid = (lo + hi) / 2
        if _check(_make(inst, cands, theta / mid, budget0), floors)[0]:
            hi = mid
        else:
            lo = mid
    return hi, True


def _bisect_lower(inst, cands, theta, base_floors, budget0: float) -> Tuple[float, bool]:
    lo, hi = 1.0, BISECT_HI

    def floors_at(m: float) -> Dict[str, int]:
        return {g: max(1, int(f / m)) for g, f in base_floors.items()}

    if not _check(_make(inst, cands, theta, budget0), floors_at(hi))[0]:
        return float("inf"), False
    for _ in range(BISECT_ITERS):
        mid = (lo + hi) / 2
        if _check(_make(inst, cands, theta, budget0), floors_at(mid))[0]:
            hi = mid
        else:
            lo = mid
    return hi, True


def _bisect_n_pool(inst0, theta, floors, budget0: float,
                   idx: int) -> Tuple[float, bool]:
    """扩大参与者池（n_workers），固定原预算与下界，看能否修复不可行。

    语义：招募更多参与者（而不是给现有参与者更多路线）。对人数不足
    (`infeasible:headcount`) 应有直接修复作用；对预算紧的实例可能通过
    引入更便宜的参与者而修复。
    """
    lo, hi = 1.0, BISECT_HI

    def ok_at(m: float) -> bool:
        n_new = N_WORKERS + int(round(N_WORKERS * (m - 1.0)))
        inst = make_dense_instance(dataset=DATASET, scale=SCALE,
                                   n_workers=n_new, source="tdrive", index=idx)
        cands = build_candidates(inst, k=K, seed=1000 + idx)
        prob = _make(inst, cands, theta, budget0)
        return _check(prob, floors)[0]

    if not ok_at(hi):
        return float("inf"), False
    for _ in range(BISECT_ITERS):
        mid = (lo + hi) / 2
        if ok_at(mid):
            hi = mid
        else:
            lo = mid
    return hi, True


def _pareto(points: List[Tuple[float, float, float, float]]) -> List[Tuple[float, float, float, float]]:
    out = []
    for i, p in enumerate(points):
        dominated = False
        for j, q in enumerate(points):
            if i == j:
                continue
            if (all(q[k] <= p[k] + 1e-9 for k in range(4))
                    and any(q[k] < p[k] - 1e-9 for k in range(4))):
                dominated = True
                break
        if not dominated:
            out.append(p)
    return sorted(set(out))


def run_one(theta: float, idx: int, label: str, lower_mult: float,
            budget_tier: float) -> Optional[dict]:
    inst = make_dense_instance(dataset=DATASET, scale=SCALE, n_workers=N_WORKERS,
                               source="tdrive", index=idx)
    cands = build_candidates(inst, k=K, seed=1000 + idx)

    huge = _make(inst, cands, theta, 1e12)
    group_of = capability_groups(huge, scheme="value")
    share = dict(group_shares(group_of))
    floors = proportional_floors(share, K, 1.0)
    floors = {g: max(1, int(f * lower_mult)) for g, f in floors.items()}
    need = _need_cost(huge, group_of, floors)
    budget0 = max(1.0, need * budget_tier)

    prob0 = _make(inst, cands, theta, budget0)
    ok0, reason0 = _check(prob0, floors)
    if ok0:
        return None  # 构造未成功，跳过

    bm, b_ok = _bisect_budget(inst, cands, theta, floors, budget0)
    tm, t_ok = _bisect_theta(inst, cands, theta, floors, budget0)
    lm, l_ok = _bisect_lower(inst, cands, theta, floors, budget0)
    nm, n_ok = _bisect_n_pool(inst, theta, floors, budget0, idx)

    # 双向组合（预算 × 阈值），后两维 inf
    combos: List[Tuple[float, float, float, float]] = []
    if b_ok and t_ok:
        for b in (1.2, 1.5, 2.0, 3.0):
            if b < bm:
                sub_b = max(1.0, budget0 * b)
                t, ok = _bisect_theta(inst, cands, theta, floors, sub_b)
                if ok:
                    combos.append((b, t, float("inf"), float("inf")))
        for t in (1.2, 1.5, 2.0, 3.0):
            if t < tm:
                b, ok = _bisect_budget(inst, cands, theta / t, floors, budget0)
                if ok:
                    combos.append((b, t, float("inf"), float("inf")))

    finite = [(bm if b_ok else float("inf"), tm if t_ok else float("inf"),
               lm if l_ok else float("inf"), nm if n_ok else float("inf"))]
    combos_finite = [c for c in combos if all(x != float("inf") for x in c[:2])]
    pareto = _pareto(finite + combos_finite) if (combos_finite or finite) else []

    def fmt(x: float):
        return None if x == float("inf") else round(x, 3)

    return {
        "setting": label, "theta": theta, "instance": idx,
        "n_eligible": len(prob0.eligible),
        "failure_reason": reason0,
        "floors": floors,
        "budget0": round(budget0, 2), "need": round(need, 2),
        "budget_mult": fmt(bm), "budget_fixable": b_ok,
        "theta_mult": fmt(tm), "theta_fixable": t_ok,
        "lower_mult": fmt(lm), "lower_fixable": l_ok,
        "n_pool_mult": fmt(nm), "n_pool_fixable": n_ok,
        "pareto_points": [[fmt(a), fmt(b), fmt(c), fmt(d)]
                          for a, b, c, d in pareto],
        "provenance": "tdrive real trajectories + synthetic preferences, scheme=value",
    }


def main() -> int:
    rows: List[dict] = []
    for label, lower_mult, tier in SETTINGS:
        for theta in THETAS:
            for idx in INSTANCES:
                try:
                    r = run_one(theta, idx, label, lower_mult, tier)
                    if r is not None:
                        rows.append(r)
                        print("done %-18s theta=%.2f idx=%d reason=%-28s "
                              "budget=%s theta=%s lower=%s n_pool=%s" % (
                                  label, theta, idx, r["failure_reason"],
                                  r["budget_mult"], r["theta_mult"],
                                  r["lower_mult"], r["n_pool_mult"]))
                except Exception as exc:  # noqa: BLE001
                    rows.append({"setting": label, "theta": theta,
                                 "instance": idx, "error": repr(exc)})
                sys.stdout.flush()

    payload = {
        "provenance": {
            "kind": "pareto relaxation experiment (4 dimensions)",
            "dataset": DATASET, "scale": SCALE, "n_workers": N_WORKERS,
            "preferences": "synthetic", "urban": "synthetic",
            "note": "每个不可行实例给出四个方向的最小松弛倍数与可修性："
                    "预算/阈值/下界/参与者池；参与者池维度在固定原预算与原下界下二分，"
                    "检验招募更多参与者能否独立修复不可行",
        },
        "config": {"thetas": list(THETAS), "instances": list(INSTANCES),
                   "settings": [{"label": s[0], "lower_mult": s[1],
                                 "budget_tier": s[2]} for s in SETTINGS],
                   "k": K, "bisect_hi": BISECT_HI},
        "rows": rows,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 帕雷托最小松弛证书：4 维扩展（archive-v2 扩展）", "",
        "对不可行划分结构实例，分**四个方向**求最小松弛倍数：预算扩大倍数、"
        "阈值放宽倍数（原 θ / 新 θ）、下界削减倍数、**参与者池扩大倍数**（新 n_workers / 原 n_workers）。"
        "倍数 ≥ 1，越接近 1 越易修复。", "",
        "`unfixable` 表示该方向放大到 %.0f 倍仍不可行——这类不可行不是该维度能解决的。" %
        BISECT_HI, "",
        "| 构造类型 | θ | 实例 | 失败原因 | 预算倍数 | 阈值倍数 | 下界倍数 | 参与者池倍数 |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        if "error" in r:
            lines.append("| %s | %.2f | %d | ERROR | — | — | — | — |" % (
                r["setting"], r["theta"], r["instance"]))
            continue
        def cell(ok, val):
            return "unfixable" if not ok else ("%.2f" % val if val is not None else "—")
        lines.append("| %s | %.2f | %d | %s | %s | %s | %s | %s |" % (
            r["setting"], r["theta"], r["instance"], r["failure_reason"],
            cell(r["budget_fixable"], r["budget_mult"]),
            cell(r["theta_fixable"], r["theta_mult"]),
            cell(r["lower_fixable"], r["lower_mult"]),
            cell(r["n_pool_fixable"], r["n_pool_mult"])))
    lines += [
        "", "## 读法", "",
        "* **前三维改约束，第四维改可行域参与者规模**：预算=加钱、阈值=降要求、下界=减名额，"
        "参与者池=招募更多人（固定原预算与原下界，只增加候选参与者数量）。",
        "* 参与者池维度在**固定原预算 budget0 与原下界 floors**下二分，隔离了预算与约束变化，"
        "因此能与预算维度区分开：若预算方向 unfixable 但参与者池方向可修，说明问题在"
        "「可用参与者不足」而非「钱不够」。",
        "* 4 维帕雷托点集见 json 的 `pareto_points`：不存在另一个点在四个方向上同时 ≤ 且至少一个 <。",
        "* 用途是**决策支持而非算法保证**：告诉决策者“至少放松哪个方向多少”，"
        "并区分四种修复路径（加钱 / 降要求 / 减名额 / 扩大招募池）。",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
