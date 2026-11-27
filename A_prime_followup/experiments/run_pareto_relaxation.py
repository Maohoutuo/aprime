r"""帕雷托最小松弛证书（实验方向 E）。

    py -3.14 A_prime_followup\experiments\run_pareto_relaxation.py

核心问题：当前“不可行性诊断”只回答“是/否”，不回答“往哪个方向放松多少才能可行”。
本实验在当前**不可行**的划分结构实例上，对三个维度求“最小松弛倍数”：

| 维度 | 松弛含义 | 倍数定义 | 允许区间 |
|---|---|---|---|
| 预算 | 预算需要扩大多少倍 | 新预算 / 原预算 | >= 1 |
| 阈值 | 满意度阈值需要放宽多少 | 原 theta / 新 theta | >= 1 |
| 下界 | 各组下界需要削减多少 | 原下界 / 新下界 | >= 1 |

**关键设计（本实验的主要发现来源）**：不可行不止一种原因。
`closed_form_feasible` 会返回 `infeasible:budget`（加预算可修）或
`infeasible:headcount(g)`（该组合法人数不够，**加预算无解**）。因此每个方向的
二分必须在收敛后**验证是否真的变可行**；修不好的方向记为 `unfixable`，
而不是把二分上限当答案返回。

实验同时构造两类不可行实例：
* **类型 A（budget-bound）**：下界 ×1.5、预算档位 0.6 → 预算/阈值/下界三个方向都可能可修；
* **类型 B（headcount-bound）**：下界 ×3.0 → 组人数不够，**预算方向必然 unfixable**。

输出：每个实例的失败原因、三个方向的最小松弛倍数与可修性、帕雷托点集，
以及全局不被支配的点。

口径：只处理划分结构（`scheme=value`），用 `closed_form_feasible` 精确判定；
偏好合成，参与者 T-Drive 真实轨迹，城市属性合成。
结果：`A_prime_followup/results/pareto_relaxation.{json,md}`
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

OUT_JSON = os.path.join(HERE, "..", "results", "pareto_relaxation.json")
OUT_MD = os.path.join(HERE, "..", "results", "pareto_relaxation.md")

DATASET = "tdrive"
SCALE = "small"
N_WORKERS = 24
THETAS = (0.3, 0.6)
INSTANCES = (0, 1, 2)
K = 12
BISECT_HI = 8.0
BISECT_ITERS = 36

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


def _pareto(points: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
    out = []
    for i, p in enumerate(points):
        dominated = False
        for j, q in enumerate(points):
            if i == j:
                continue
            if (all(q[k] <= p[k] + 1e-9 for k in range(3))
                    and any(q[k] < p[k] - 1e-9 for k in range(3))):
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

    # 双向组合（仅在对应方向可修时才有意义）
    combos: List[Tuple[float, float, float]] = []
    if b_ok and t_ok:
        for b in (1.2, 1.5, 2.0, 3.0):
            if b < bm:
                sub_b = max(1.0, budget0 * b)
                t, ok = _bisect_theta(inst, cands, theta, floors, sub_b)
                if ok:
                    combos.append((b, t, float("inf")))
        for t in (1.2, 1.5, 2.0, 3.0):
            if t < tm:
                b, ok = _bisect_budget(inst, cands, theta / t, floors, budget0)
                if ok:
                    combos.append((b, t, float("inf")))

    finite = [(bm if b_ok else float("inf"), tm if t_ok else float("inf"),
               lm if l_ok else float("inf"))]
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
        "pareto_points": [[fmt(a), fmt(b), fmt(c)] for a, b, c in pareto],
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
                              "budget=%s theta=%s lower=%s" % (
                                  label, theta, idx, r["failure_reason"],
                                  r["budget_mult"], r["theta_mult"], r["lower_mult"]))
                except Exception as exc:  # noqa: BLE001
                    rows.append({"setting": label, "theta": theta,
                                 "instance": idx, "error": repr(exc)})
                sys.stdout.flush()

    payload = {
        "provenance": {
            "kind": "pareto relaxation experiment",
            "dataset": DATASET, "scale": SCALE, "n_workers": N_WORKERS,
            "preferences": "synthetic", "urban": "synthetic",
            "note": "每个不可行实例给出三个方向的最小松弛倍数与可修性；"
                    "unfixable 表示该方向无论放大到 BISECT_HI 倍都无法可行",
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
        "# 帕雷托最小松弛证书（实验方向 E）", "",
        "对不可行划分结构实例，分三个方向求**最小松弛倍数**：预算扩大倍数、"
        "阈值放宽倍数（原 θ / 新 θ）、下界削减倍数。倍数 ≥ 1，越接近 1 越易修复。", "",
        "`unfixable` 表示该方向放大到 %.0f 倍仍不可行——这类不可行不是钱能解决的。" %
        BISECT_HI, "",
        "| 构造类型 | θ | 实例 | 失败原因 | 预算倍数 | 阈值倍数 | 下界倍数 |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        if "error" in r:
            lines.append("| %s | %.2f | %d | ERROR | — | — | — |" % (
                r["setting"], r["theta"], r["instance"]))
            continue
        def cell(ok, val):
            return "unfixable" if not ok else ("%.2f" % val if val is not None else "—")
        lines.append("| %s | %.2f | %d | %s | %s | %s | %s |" % (
            r["setting"], r["theta"], r["instance"], r["failure_reason"],
            cell(r["budget_fixable"], r["budget_mult"]),
            cell(r["theta_fixable"], r["theta_mult"]),
            cell(r["lower_fixable"], r["lower_mult"])))
    lines += [
        "", "## 读法", "",
        "* 每个实例失败原因决定了**哪些方向能修**：`infeasible:budget` 可由加预算或放宽阈值修复；"
        "`infeasible:headcount(g)` 是某组合法人数不够，**加预算无效**，只能削减下界或扩大候选池。",
        "* 这条区分就是本实验的主要发现：**不可行性诊断若不报原因，就无法给出可执行的修复建议**。",
        "* 帕雷托点集见 json 的 `pareto_points`：不存在另一个点在三个方向上同时 ≤ 且至少一个 <。",
        "* 用途是**决策支持而非算法保证**：告诉决策者“至少放松哪个方向多少”，可与预算方谈判。",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
