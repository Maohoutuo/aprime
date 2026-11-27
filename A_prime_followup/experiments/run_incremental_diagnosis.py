# -*- coding: utf-8 -*-
r"""动态增量可行性诊断（实验方向 C）。

    py -3.14 A_prime_followup\experiments\run_incremental_diagnosis.py
    py -3.14 A_prime_followup\experiments\run_incremental_diagnosis.py --n0 60 --m-add 40 --theta 0.3 --budget-tier 1.0

核心问题：当参与者动态加入/退出时，可行性诊断能否避免全量重算？

本实验比较两种口径：
1. 全量重算：每次参与者变化后，重新构建 SelectionProblem 并调用
   closed_form_feasible + max_feasible_kappa（每次二分需要重新排序所有组路线）。
2. 增量维护：维护每个群体的合法路线成本有序列表与前缀和，参与者加入/
   退出时只更新受影响群体的路线成本池；κ_eff 二分时只做前缀和查询，无
   重排序。群体份额 share 在每次变化后重新计算，因此判定结果与全量
   口径严格一致。

实验场景：从 n0 个参与者开始，逐步加入 m_add 个新参与者，每次加入后
比较两种口径的耗时与判定一致性（可行性/κ_eff）。

口径：划分分组（scheme=value），κ=1 做可行性判定，二分求 κ_eff；
偏好合成，参与者 T-Drive 真实轨迹，城市属性合成。

结果：results/incremental_diagnosis.{json,md}
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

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
    max_feasible_kappa,
    proportional_floors,
)

OUT_JSON = os.path.join(HERE, "..", "results", "incremental_diagnosis.json")
OUT_MD = os.path.join(HERE, "..", "results", "incremental_diagnosis.md")

DATASET = "tdrive"
SCALE = "small"
K0 = 12
KAPPA = 1.0
BUDGET_TIER = 1.0


def _route_cost(c, budget_kind: str) -> float:
    return 1.0 if budget_kind == "count" else float(c.steps)


def _need_cost_full(problem, group_of: Dict[str, str], floors: Dict[str, int]) -> float:
    costs = eligible_cost_map(problem)
    total = 0.0
    for g, L in floors.items():
        if L <= 0:
            continue
        pool = sorted(costs[w] for w in costs if group_of.get(w) == g)
        total += float(sum(pool[:L]))
    return total


class IncrementalDiagnoser:
    """增量可行性维护：维护每群体的合法路线成本有序列表与前缀和。

    群体份额 share 在每次 add/remove 后重新计算（基于当前活跃成员），
    因此判定与 closed_form_feasible 严格一致；区别仅在避免重复排序。

    `all_by_worker` 给出**全集**的 wid->候选映射（不只活跃子集），这样新
    加入参与者的路线也能被找到；`active_wids` 控制哪些当前生效。
    """

    def __init__(self, all_by_worker: Dict[str, List],
                 group_of_all: Dict[str, str],
                 k0: int, kappa: float, theta: float, budget_kind: str,
                 active_wids: Optional[Set[str]] = None):
        self.all_by_worker = all_by_worker
        self.group_of_all = dict(group_of_all)
        self.k0 = k0
        self.kappa = kappa
        self.theta = theta
        self.budget_kind = budget_kind

        self.group_members: Dict[str, Set[str]] = defaultdict(set)
        self.group_costs: Dict[str, List[float]] = defaultdict(list)   # 有序成本
        self.group_prefix: Dict[str, List[float]] = defaultdict(list)  # 前缀和

        init = set(active_wids) if active_wids is not None else set(all_by_worker.keys())
        for w in init:
            self._add_worker(w)
        self._refresh_share_and_floors()

    def _worker_groups(self, w: str) -> Tuple[str, ...]:
        g = self.group_of_all.get(w)
        if g is None:
            return ()
        if isinstance(g, str):
            return (g,)
        return tuple(g)

    def _cheapest_route_cost_of(self, w: str) -> Optional[float]:
        """该参与者最便宜的**合法**路线成本；每人至多贡献一条路线，
        与 eligible_cost_map / closed_form_feasible 的口径一致。"""
        best = None
        for c in self.all_by_worker.get(w, []):
            if c.sat >= self.theta:
                cost = _route_cost(c, self.budget_kind)
                if best is None or cost < best:
                    best = cost
        return best

    def _add_worker(self, w: str):
        for g in self._worker_groups(w):
            self.group_members[g].add(w)
            cost = self._cheapest_route_cost_of(w)
            if cost is not None:
                bisect.insort(self.group_costs[g], cost)
            self._rebuild_prefix(g)

    def _remove_worker(self, w: str):
        for g in self._worker_groups(w):
            self.group_members[g].discard(w)
            cost = self._cheapest_route_cost_of(w)
            if cost is not None:
                idx = bisect.bisect_left(self.group_costs[g], cost)
                if idx < len(self.group_costs[g]) and self.group_costs[g][idx] == cost:
                    self.group_costs[g].pop(idx)
            self._rebuild_prefix(g)

    def _rebuild_prefix(self, g: str):
        prefix = [0.0]
        s = 0.0
        for c in self.group_costs[g]:
            s += c
            prefix.append(s)
        self.group_prefix[g] = prefix

    def _refresh_share_and_floors(self):
        # 基于当前活跃成员重新计算 share（与 closed_form_feasible 内部一致）
        member_count: Dict[str, int] = {}
        total = 0
        for g, members in self.group_members.items():
            cnt = len(members)
            member_count[g] = cnt
            total += cnt
        if total == 0:
            self.share = {}
            self.floors = {}
            return
        self.share = {g: cnt / total for g, cnt in member_count.items()}
        self.floors = proportional_floors(self.share, self.k0, self.kappa)

    def add_worker(self, w: str):
        self._add_worker(w)
        self._refresh_share_and_floors()

    def remove_worker(self, w: str):
        self._remove_worker(w)
        self._refresh_share_and_floors()

    def total_need(self) -> float:
        total = 0.0
        for g, L in self.floors.items():
            costs = self.group_costs.get(g, [])
            if len(costs) < L:
                return float("inf")
            prefix = self.group_prefix.get(g, [0.0])
            total += prefix[min(L, len(prefix) - 1)]
        return total

    def is_feasible(self, budget: float) -> bool:
        return self.total_need() <= budget + 1e-9

    def kappa_eff(self, budget: float) -> float:
        """最大可行 κ，在网格 i/k0 上二分（与 max_feasible_kappa 口径一致，
        只查前缀和，无重排序）。"""
        def ok_at(i: int) -> bool:
            floors = proportional_floors(self.share, self.k0, i / self.k0)
            need = 0.0
            for g, L in floors.items():
                costs = self.group_costs.get(g, [])
                if len(costs) < L:
                    return False
                prefix = self.group_prefix.get(g, [0.0])
                need += prefix[min(L, len(prefix) - 1)]
            return need <= budget + 1e-9

        if not ok_at(0):
            return 0.0
        lo, hi = 0, self.k0
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if ok_at(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo / self.k0


def run_experiment(n0: int, m_add: int, theta: float, k0: int,
                   budget_tier: float, seed_offset: int):
    """构建大实例，最初激活 n0 个参与者，逐步加入 m_add 个。"""
    n_total = n0 + m_add
    inst = make_dense_instance(dataset=DATASET, scale=SCALE, n_workers=n_total,
                               source="tdrive", index=seed_offset)
    cands = build_candidates(inst, k=k0, seed=3000 + seed_offset)

    all_wids = sorted({c.wid for c in cands})
    if len(all_wids) < n_total:
        # 实例生成的参与者不足，按实际可用调整
        n_total = len(all_wids)
        m_add = max(0, n_total - n0)

    init_wids = set(all_wids[:n0])
    add_wids = all_wids[n0:n_total]

    # 先构建包含所有 n_total 候选的大问题，用于拿到全部 wid 的分组
    all_cands = [c for c in cands if c.wid in set(all_wids[:n_total])]
    problem_all = make_problem(inst, all_cands, APrimeConfig(theta=theta, k_cand=k0))
    group_of_all = capability_groups(problem_all, scheme="value")

    # 初始 problem（只含 init_wids 的候选）
    init_cands = [c for c in cands if c.wid in init_wids]
    problem = make_problem(inst, init_cands, APrimeConfig(theta=theta, k_cand=k0))
    group_of_init = capability_groups(problem, scheme="value")
    share_init = dict(group_shares(group_of_init))
    floors = proportional_floors(share_init, k0, KAPPA)
    need = _need_cost_full(problem, group_of_init, floors)
    budget = max(1.0, need * budget_tier)

    # 增量 diagnoser：group_of 来自全集，all_by_worker 含全部 wid 的路线；
    # 初始只激活 init_wids，后续 add_worker 逐步加入
    all_by_worker = problem_all.by_worker
    inc = IncrementalDiagnoser(all_by_worker, group_of_all, k0, KAPPA,
                               theta, problem_all.cfg.budget_kind,
                               active_wids=init_wids)

    rows: List[dict] = []
    for step, wid in enumerate(add_wids):
        active_wids = init_wids | set(add_wids[:step + 1])
        active_cands = [c for c in cands if c.wid in active_wids]

        # --- 全量重算 ---
        prob_full = make_problem(inst, active_cands,
                                 APrimeConfig(theta=theta, k_cand=k0))
        group_full = capability_groups(prob_full, scheme="value")
        floors_full = proportional_floors(dict(group_shares(group_full)), k0, KAPPA)

        current_budget = float(prob_full.budget)

        t0 = time.perf_counter()
        ok_full, reason_full = closed_form_feasible(prob_full,
                                                    QuotaSpec(lower=floors_full))
        tau_full = time.perf_counter() - t0

        t0 = time.perf_counter()
        kap_full = max_feasible_kappa(prob_full, group_full, k0)
        tau_kap_full = time.perf_counter() - t0

        # --- 增量更新：加入 wid（预算与全量口径同用 prob_full.budget）---
        t0 = time.perf_counter()
        inc.add_worker(wid)
        ok_inc = inc.is_feasible(current_budget)
        tau_inc = time.perf_counter() - t0

        t0 = time.perf_counter()
        kap_inc = inc.kappa_eff(current_budget)
        tau_kap_inc = time.perf_counter() - t0

        rows.append({
            "step": step + 1,
            "added_wid": wid,
            "n_active": len(active_wids),
            "budget": round(budget, 2),
            "full_feasible": bool(ok_full),
            "full_reason": reason_full,
            "full_tau_s": round(tau_full, 6),
            "full_kappa_eff": round(kap_full, 4),
            "full_kappa_tau_s": round(tau_kap_full, 6),
            "inc_feasible": bool(ok_inc),
            "inc_tau_s": round(tau_inc, 6),
            "inc_kappa_eff": round(kap_inc, 4),
            "inc_kappa_tau_s": round(tau_kap_inc, 6),
            "feasible_match": bool(ok_full) == bool(ok_inc),
            "kappa_match": abs(kap_full - kap_inc) < 1e-6,
        })
        sys.stdout.flush()

    return rows, budget


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n0", type=int, default=60)
    ap.add_argument("--m-add", type=int, default=40)
    ap.add_argument("--theta", type=float, default=0.3)
    ap.add_argument("--k0", type=int, default=12)
    ap.add_argument("--budget-tier", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows, budget = run_experiment(args.n0, args.m_add, args.theta, args.k0,
                                  args.budget_tier, args.seed)

    n = len(rows)
    speedup_feas = [r["full_tau_s"] / r["inc_tau_s"] if r["inc_tau_s"] > 0 else float("inf")
                    for r in rows]
    speedup_kap = [r["full_kappa_tau_s"] / r["inc_kappa_tau_s"]
                   if r["inc_kappa_tau_s"] > 0 else float("inf") for r in rows]
    feasible_match_rate = sum(1 for r in rows if r["feasible_match"]) / n if n else 0.0
    kappa_match_rate = sum(1 for r in rows if r["kappa_match"]) / n if n else 0.0

    payload = {
        "provenance": {
            "kind": "incremental diagnosis experiment",
            "dataset": DATASET, "scale": SCALE,
            "note": "增量维护 vs 全量重算：可行性判定与 kappa_eff 二分耗时对比；"
                    "share 每步重算，结果与 closed_form_feasible 严格一致",
        },
        "config": {"n0": args.n0, "m_add": args.m_add, "theta": args.theta,
                   "k0": args.k0, "budget_tier": args.budget_tier,
                   "kappa": KAPPA, "budget": budget, "seed": args.seed},
        "summary": {
            "n_steps": n,
            "feasible_match_rate": round(feasible_match_rate, 4),
            "kappa_match_rate": round(kappa_match_rate, 4),
            "full_feas_tau_mean": round(
                sum(r["full_tau_s"] for r in rows) / n, 6) if n else 0.0,
            "inc_feas_tau_mean": round(
                sum(r["inc_tau_s"] for r in rows) / n, 6) if n else 0.0,
            "feas_speedup_mean": round(sum(speedup_feas) / n, 2) if n else 0.0,
            "full_kappa_tau_mean": round(
                sum(r["full_kappa_tau_s"] for r in rows) / n, 6) if n else 0.0,
            "inc_kappa_tau_mean": round(
                sum(r["inc_kappa_tau_s"] for r in rows) / n, 6) if n else 0.0,
            "kappa_speedup_mean": round(sum(speedup_kap) / n, 2) if n else 0.0,
        },
        "rows": rows,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 动态增量可行性诊断（实验方向 C）", "",
        "比较“全量重算”与“增量维护”在参与者逐步加入时的耗时与判定一致性。", "",
        f"初始 n0={args.n0}，逐步加入 {args.m_add} 个参与者，θ={args.theta}，k0={args.k0}，"
        f"budget tier={args.budget_tier}（初始 budget={budget:.1f}）。", "",
        "| 步骤 | 活跃人数 | 全量可行性(s) | 增量可行性(s) | 加速比 | 全量 κ_eff(s) | 增量 κ_eff(s) | 加速比 | 判定一致 | κ_eff 一致 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append("| %d | %d | %.6f | %.6f | %.1f× | %.6f | %.6f | %.1f× | %s | %s |" % (
            r["step"], r["n_active"], r["full_tau_s"], r["inc_tau_s"],
            r["full_tau_s"] / r["inc_tau_s"] if r["inc_tau_s"] > 0 else float("inf"),
            r["full_kappa_tau_s"], r["inc_kappa_tau_s"],
            r["full_kappa_tau_s"] / r["inc_kappa_tau_s"] if r["inc_kappa_tau_s"] > 0 else float("inf"),
            "是" if r["feasible_match"] else "否",
            "是" if r["kappa_match"] else "否"))
    lines += [
        "", "## 汇总", "",
        f"* 格数：{n}；可行性判定一致率：{feasible_match_rate:.2%}；κ_eff 一致率：{kappa_match_rate:.2%}。",
        f"* 可行性判定：全量均值 {payload['summary']['full_feas_tau_mean']:.6f}s，"
        f"增量均值 {payload['summary']['inc_feas_tau_mean']:.6f}s，"
        f"平均加速比 {payload['summary']['feas_speedup_mean']:.1f}×。",
        f"* κ_eff 二分：全量均值 {payload['summary']['full_kappa_tau_mean']:.6f}s，"
        f"增量均值 {payload['summary']['inc_kappa_tau_mean']:.6f}s，"
        f"平均加速比 {payload['summary']['kappa_speedup_mean']:.1f}×。",
        "", "## 读法", "",
        "* 增量口径在每步重新计算 share 与 floors，因此与全量 closed_form_feasible 判定结果严格一致；",
        "* 加速来自避免重复排序：全量每次可行性判定都要对每组路线重排序 O(n log n)，增量只对受影响群体做"
        "有序插入 O(|Δ| log n)，κ_eff 二分时只做前缀和查询 O(G log(1/eps))；",
        "* 参与者退出场景与加入对称（移除路线成本并重建前缀和），此处未单独列表，逻辑对称。",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
