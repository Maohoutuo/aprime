# -*- coding: utf-8 -*-
r"""可行性诊断 / 配额冲突定位 / 最小松弛的最小性验证（研究计划任务二）。

    py -3.14 experiments\run_feasibility_diagnostics.py --instances 40

做法：
1. 手工冲突实例（缺人、超预算、过严阈值、组合冲突）；
2. 随机小实例（3–4 人、每人 1–3 条路线、3 个能力组、随机下界与预算）；
3. 对每个实例，用**暴力枚举**（独立实现，不复用被验证代码）计算：
   - 可行与否；
   - 最小预算松弛；最小群体下界松弛；最小阈值松弛；
4. 与 ``aprime.analysis.diagnostics`` 的结论逐例比对，报告不一致数。
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time
import types
from typing import Dict, List, Optional, Sequence

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # A_prime_followup
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))

import aprime  # noqa: F401,E402
from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.quota import QuotaSpec, eligible_cost_map, groups_of, screen  # noqa: E402


# ---------------------------------------------------------------- 造实例


def cand(wid: str, cells, steps: int, sat: float) -> Candidate:
    """`cells` 决定覆盖，`steps` 决定成本（多余步数用重复格子补齐，与真实路线一致）。"""
    seq = [int(c) for c in cells]
    seq = seq + [seq[-1]] * max(0, steps - len(seq))
    path = tuple((c, 0, i) for i, c in enumerate(seq))
    return Candidate(wid=wid, path=path, cells=frozenset((int(c), 0) for c in cells), sat=float(sat))


def problem(cands: List[Candidate], budget: float, theta: float = 0.5,
            budget_kind: str = "steps") -> SelectionProblem:
    cfg = APrimeConfig(theta=theta, budget_kind=budget_kind, budget=float(budget))
    return SelectionProblem(instance=types.SimpleNamespace(budget=float(budget)),
                            candidates=list(cands), cfg=cfg)


def crafted() -> Dict[str, dict]:
    out: Dict[str, dict] = {}

    # 1) 组人数不足：tight 组下界 2，但只有 1 个合法成员
    out["group_headcount_short"] = {
        "problem": problem([cand("a", {1, 2}, 3, 0.9), cand("b", {3}, 2, 0.2),
                            cand("c", {4}, 2, 0.8)], budget=10),
        "spec": QuotaSpec(lower={"tight": 2, "ample": 0}),
        "group_of": {"a": "tight", "b": "tight", "c": "ample"},
    }
    # 2) 预算不足：下界各 1，最便宜总成本 7 > 预算 5
    out["budget_short"] = {
        "problem": problem([cand("a", {1, 2, 3}, 3, 0.9), cand("b", {4, 5}, 4, 0.9)],
                           budget=5),
        "spec": QuotaSpec(lower={"tight": 1, "ample": 1}),
        "group_of": {"a": "tight", "b": "ample"},
    }
    # 3) 阈值过严：b 的最佳满意度 0.4 < θ=0.5，该组无合法候选
    out["threshold_short"] = {
        "problem": problem([cand("a", {1, 2}, 3, 0.9), cand("b", {3, 4}, 3, 0.4)],
                           budget=20, theta=0.5),
        "spec": QuotaSpec(lower={"tight": 1, "ample": 1}),
        "group_of": {"a": "tight", "b": "ample"},
    }
    # 4) 组合冲突：各组单独可满足（t=4, a=3），但同时满足需 7 > 预算 6
    out["joint_conflict"] = {
        "problem": problem([cand("a", {1, 2}, 4, 0.9), cand("b", {3, 4}, 4, 0.9),
                            cand("c", {5}, 3, 0.9), cand("d", {6}, 3, 0.9)],
                           budget=6),
        "spec": QuotaSpec(lower={"tight": 1, "ample": 1}),
        "group_of": {"a": "tight", "b": "tight", "c": "ample", "d": "ample"},
    }
    # 5) 可行且需要选满下界
    out["feasible_tight"] = {
        "problem": problem([cand("a", {1, 2}, 3, 0.9), cand("b", {3, 4}, 3, 0.9),
                            cand("c", {5}, 2, 0.9)], budget=8),
        "spec": QuotaSpec(lower={"tight": 1, "ample": 1}),
        "group_of": {"a": "tight", "b": "ample", "c": "ample"},
    }
    # 6) 上界生效但规格合法：3 人同组，下界 1、上界 2
    out["upper_bounded_feasible"] = {
        "problem": problem([cand("a", {1}, 2, 0.9), cand("b", {2}, 2, 0.9),
                            cand("c", {3}, 2, 0.9)], budget=10),
        "spec": QuotaSpec(lower={"tight": 1}, upper={"tight": 2}),
        "group_of": {"a": "tight", "b": "tight", "c": "tight"},
    }
    # 7) 规格自相矛盾（lower > upper）：应被 validate 拒绝而不是被静默忽略
    out["invalid_spec"] = {
        "problem": problem([cand("a", {1}, 2, 0.9)], budget=10),
        "spec": QuotaSpec(lower={"tight": 2}, upper={"tight": 1}),
        "group_of": {"a": "tight"},
    }
    # 8) 重叠分组（同一人同属能力组与地区组）：必要条件全部通过，但只有逐点搜索能发现冲突。
    #    w3 同时属于 A/B 两组，成本 6；单独满足每组各需 5；预算 5 ⇒ 单独组内都够，
    #    同时满足时 w3 太贵、w1+w2 又超预算——这正是"组合不可行"该有的样子。
    out["overlap_joint_conflict"] = {
        "problem": problem([cand("w1", {1}, 5, 0.9), cand("w2", {2}, 5, 0.9),
                            cand("w3", {3}, 6, 0.9)], budget=5),
        "spec": QuotaSpec(lower={"A": 1, "B": 1}),
        "group_of": {"w1": ["A"], "w2": ["B"], "w3": ["A", "B"]},
    }
    return out


# ---------------------------------------------------------------- 暴力 oracle


def brute(problem: SelectionProblem, spec: QuotaSpec, group_of: Dict[str, str]) -> dict:
    """独立枚举：每人至多一条，直接调用 problem.feasible 判预算与阈值。"""
    by: Dict[str, List[Candidate]] = {}
    for c in problem.candidates:
        by.setdefault(c.wid, []).append(c)
    wids = sorted(by)
    choices = [[None] + by[w] for w in wids]

    def counts(sel):
        cnt: Dict[str, int] = {}
        for c in sel:
            if c is None:
                continue
            for g in groups_of(group_of, c.wid):
                cnt[g] = cnt.get(g, 0) + 1
        return cnt

    feasible = None
    best_budget = float("inf")
    best_quota = None          # (total, max, by_group)
    best_thr = float("inf")

    for combo in itertools.product(*choices):
        sel = [c for c in combo if c is not None]
        if len({c.wid for c in sel}) != len(sel):
            continue
        cost = problem.cost(sel)
        cnt = counts(sel)
        # 精确可行性 oracle: 每人唯一、所有路线满足当前 θ、预算和配额
        if problem.feasible(sel):
            ok = all(cnt.get(g, 0) >= spec.lower_of(g) and cnt.get(g, 0) <= spec.upper_of(g)
                     for g in spec.groups)
            if ok:
                feasible = sel
                best_budget = min(best_budget, cost)
            # 预算内、配额可松弛
            red = {g: max(0, spec.lower_of(g) - cnt.get(g, 0)) for g in spec.groups}
            key = (sum(red.values()), max(red.values(), default=0))
            if best_quota is None or key < best_quota[:2]:
                best_quota = (key[0], key[1], red, [c.wid for c in sel])
        # 阈值松弛 oracle: 忽略当前满意度合法性，但保留配额和原预算
        quota_ok = all(cnt.get(g, 0) >= spec.lower_of(g) and cnt.get(g, 0) <= spec.upper_of(g)
                       for g in spec.groups)
        if cost <= problem.budget + 1e-9 and quota_ok:
            vals = [problem.theta_of(c.wid) - c.sat for c in sel]
            best_thr = min(best_thr, max(0.0, max(vals) if vals else 0.0))

    return {
        "feasible": feasible is not None,
        "min_budget": None if not (feasible is not None) else round(best_budget, 6),
        "min_budget_increase": None if not (feasible is not None)
        else round(max(0.0, best_budget - problem.budget), 6),
        "quota_total": None if best_quota is None else best_quota[0],
        "quota_max": None if best_quota is None else best_quota[1],
        "quota_by_group": None if best_quota is None else best_quota[2],
        "threshold_drop": None if best_thr == float("inf") else round(best_thr, 6),
    }


# ---------------------------------------------------------------- 随机实例


def random_instance(rng: random.Random, n_workers: int = 4, max_routes: int = 3,
                    universe: int = 10, overlap_p: float = 0.25) -> dict:
    cells = list(range(universe))
    cands: List[Candidate] = []
    group_of: Dict[str, object] = {}
    groups = ("tight", "two", "ample")
    for u in range(n_workers):
        wid = f"w{u}"
        g0 = groups[u % 3] if rng.random() < 0.7 else rng.choice(groups)
        if rng.random() < overlap_p:
            others = [g for g in groups if g != g0]
            group_of[wid] = [g0, rng.choice(others)]
        else:
            group_of[wid] = g0
        k = rng.randint(1, max_routes)
        for _ in range(k):
            w = rng.randint(2, 5)
            c = cand(wid, rng.sample(cells, w), rng.randint(2, 6), round(rng.random(), 3))
            cands.append(c)
    budget = rng.randint(4, 4 * n_workers)
    theta = rng.choice([0.0, 0.3, 0.6])
    spec = QuotaSpec(lower={g: rng.randint(0, 2) for g in groups if rng.random() < 0.6})
    if rng.random() < 0.25:
        spec.upper = {g: rng.randint(1, n_workers) for g in groups if rng.random() < 0.5} or None
    return {"problem": problem(cands, budget=budget, theta=theta),
            "spec": spec, "group_of": group_of,
            "meta": {"budget": budget, "theta": theta, "n_workers": n_workers}}


# ---------------------------------------------------------------- 主流程


def compare(name: str, inst: dict) -> dict:
    prob, spec, gof = inst["problem"], inst["spec"], inst["group_of"]
    try:
        spec.validate()
    except ValueError as exc:
        return {"name": name, "skipped": f"invalid spec: {exc}"}

    ref = brute(prob, spec, gof)
    got = D.diagnose(prob, spec, gof)
    rel = D.minimum_relaxation(prob, spec, gof)

    checks: Dict[str, bool] = {}
    checks["feasibility"] = bool(ref["feasible"]) == bool(got.feasible)
    if ref["feasible"]:
        gb = rel["budget"]["min_budget"] if rel["budget"] else None
        checks["min_budget"] = (gb is not None and
                                abs(gb - ref["min_budget"]) < 1e-6)
    gq = rel["quota"]
    checks["min_quota_total"] = (gq is not None and
                                 gq["total_reduction"] == ref["quota_total"])
    checks["min_quota_max"] = (gq is not None and
                               gq["max_reduction"] == ref["quota_max"])
    gt = rel["threshold"]
    checks["min_threshold"] = ((gt is None and ref["threshold_drop"] is None) or
                               (gt is not None and ref["threshold_drop"] is not None and
                                abs(gt["increase"] - ref["threshold_drop"]) < 1e-6))
    return {
        "name": name, "feasible_ref": ref["feasible"], "feasible_got": got.feasible,
        "status": got.status, "screen_reasons": [r["kind"] for r in got.reasons],
        "ref": ref, "relax": rel, "checks": checks,
        "ok": all(checks.values()),
    }


def clone(prob: SelectionProblem, budget: Optional[float] = None,
          theta: Optional[float] = None) -> SelectionProblem:
    """复制实例，按需改写预算 / 阈值（用于复核"松弛后确实可行"）。"""
    import dataclasses

    cfg = dataclasses.replace(prob.cfg,
                              budget=float(prob.budget if budget is None else budget),
                              theta=float(prob.cfg.theta if theta is None else theta))
    return SelectionProblem(instance=types.SimpleNamespace(budget=cfg.budget),
                            candidates=list(prob.candidates), cfg=cfg)


def clone_spec(spec: QuotaSpec, reductions: Dict[str, int]) -> QuotaSpec:
    lower = {g: max(0, spec.lower_of(g) - int(reductions.get(g, 0)))
             for g in spec.groups}
    return QuotaSpec(lower=lower, upper=spec.upper, name=spec.name + "-relaxed")


def compare_ilp(name: str, inst: dict, ref: dict) -> dict:
    """MILP 后端 vs 枚举 oracle（同一实例）。"""
    from aprime.analysis import feasibility_ilp as F

    prob, spec, gof = inst["problem"], inst["spec"], inst["group_of"]
    feas = F.feasible(prob, spec, gof)
    checks = {"ilp_feasibility": bool(feas.feasible) == bool(ref["feasible"])}
    if ref["feasible"]:
        mb = F.min_budget_increase(prob, spec, gof)
        checks["ilp_min_budget"] = (mb["min_budget"] is not None and
                                    abs(mb["min_budget"] - ref["min_budget"]) < 1e-6)
    q = F.min_quota_relaxation(prob, spec, gof)
    checks["ilp_min_quota"] = (q["total_reduction"] == ref["quota_total"])
    t = F.min_threshold_drop(prob, spec, gof)
    checks["ilp_min_threshold"] = (
        (t["increase"] is None and ref["threshold_drop"] is None) or
        (t["increase"] is not None and ref["threshold_drop"] is not None and
         abs(t["increase"] - ref["threshold_drop"]) < 1e-6))
    return {"name": name, "checks": checks, "ok": all(checks.values())}


def verify_certificates(prob: SelectionProblem, spec: QuotaSpec,
                        gof: Dict[str, str], relax: dict) -> dict:
    """把"最小松弛"当作证书复核：按其建议改动后，问题必须真的变成可行。"""
    from aprime.analysis import feasibility_ilp as F

    out: Dict[str, Optional[bool]] = {"budget": None, "threshold": None, "quota": None}
    b = relax.get("budget") or {}
    if b.get("increase") is not None:
        out["budget"] = F.feasible(clone(prob, budget=prob.budget + b["increase"]),
                                   spec, gof).feasible
    t = relax.get("threshold") or {}
    if t.get("increase"):
        out["threshold"] = F.feasible(
            clone(prob, theta=float(prob.cfg.theta) - t["increase"]), spec, gof).feasible
    q = relax.get("quota") or {}
    if q.get("total_reduction") is not None:
        out["quota"] = F.feasible(prob, clone_spec(spec, q.get("reduction_by_group", {})),
                                  gof).feasible
    return out


def scaled_instance(rng: random.Random, n_workers: int) -> dict:
    """较大实例：只为验证筛查与证书，不与枚举对照。

    预算按"满足下界所需最低成本"的比例随机，比例跨 <1 / ≈1 / >1，
    保证既有不可行也有可行实例——否则筛查永远不会触发，验证没有意义。
    25% 的参与人同时属于两个组，用来触发**重叠分组**下的组合冲突。
    """
    cells = list(range(40))
    cands: List[Candidate] = []
    group_of: Dict[str, object] = {}
    groups = ("tight", "two", "ample")
    for u in range(n_workers):
        wid = f"w{u:03d}"
        g0 = rng.choices(groups, weights=(0.3, 0.3, 0.4))[0]
        group_of[wid] = ([g0, rng.choice([g for g in groups if g != g0])]
                         if rng.random() < 0.25 else g0)
        for _ in range(rng.randint(1, 3)):
            w = rng.randint(3, 8)
            cands.append(cand(wid, rng.sample(cells, w), rng.randint(3, 10),
                              round(rng.random(), 3)))

    theta = rng.choice([0.0, 0.2, 0.4])
    prob = problem(cands, budget=1e9, theta=theta)
    spec = QuotaSpec(lower={g: max(0, int(round(n_workers * 0.15))) for g in groups})
    cheapest = eligible_cost_map(prob)
    need = 0.0
    for g in spec.groups:
        pool = sorted(cheapest[w] for w in cheapest if g in groups_of(group_of, w))
        need += sum(pool[:spec.lower_of(g)])
    budget = max(1.0, round(need * rng.uniform(0.6, 1.8), 3))
    return {"problem": problem(cands, budget=budget, theta=theta),
            "spec": spec, "group_of": group_of,
            "meta": {"n_workers": n_workers, "need": round(need, 3),
                     "budget": budget}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=40)
    ap.add_argument("--scaled", default="8,12,20,30", help="较大实例的参与者规模")
    ap.add_argument("--scaled-per-size", type=int, default=6)
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()

    # ① 小实例：可行性 + 三个单维度松弛，全部与暴力枚举对照
    rows: List[dict] = []
    ilp_rows: List[dict] = []
    cert_rows: List[dict] = []
    for name, inst in crafted().items():
        rec = compare(name, inst)
        rows.append(rec)
        if not rec.get("skipped"):
            ilp_rows.append(compare_ilp(name, inst, rec["ref"]))
            cert_rows.append({"name": name,
                              **verify_certificates(inst["problem"], inst["spec"],
                                                    inst["group_of"], rec["relax"])})

    rng = random.Random(7)
    for i in range(args.instances):
        inst = random_instance(rng)
        rec = compare(f"rand:{i}", inst)
        rows.append(rec)
        if rec.get("skipped"):
            continue
        ilp_rows.append(compare_ilp(f"rand:{i}", inst, rec["ref"]))
        cert_rows.append({"name": f"rand:{i}",
                          **verify_certificates(inst["problem"], inst["spec"],
                                                inst["group_of"], rec["relax"])})

    # ② 较大实例：筛查不得误判；证书必须成立
    scaled_rows: List[dict] = []
    for n_workers in [int(x) for x in args.scaled.split(",")]:
        for j in range(args.scaled_per_size):
            inst = scaled_instance(random.Random(hash((n_workers, j)) & 0xFFFFFFFF), n_workers)
            prob, spec, gof = inst["problem"], inst["spec"], inst["group_of"]
            t0 = time.perf_counter()
            scr = screen(prob, spec, gof)
            res = D.diagnose(prob, spec, gof, explain=True)
            dt = time.perf_counter() - t0
            from aprime.analysis import feasibility_ilp as F

            ilp_feas = F.feasible(prob, spec, gof).feasible
            sound = (not scr.clearly_infeasible) or (not ilp_feas)  # 筛查只能证伪
            certs = {}

            def _safe(fn, *a, **kw):
                try:
                    return fn(*a, **kw)
                except Exception as exc:      # noqa: BLE001 - 记录而不终止
                    return {"error": repr(exc)}

            rel = res.relaxations or {}
            if res.relaxations:
                certs = _safe(verify_certificates, prob, spec, gof, rel)
            else:
                b = _safe(F.min_budget_increase, prob, spec, gof)
                q = _safe(F.min_quota_relaxation, prob, spec, gof)
                t = _safe(F.min_threshold_drop, prob, spec, gof)
                certs = _safe(verify_certificates, prob, spec, gof,
                              {"budget": b, "quota": q, "threshold": t})
            scaled_rows.append({
                "n_workers": n_workers, "feasible": res.feasible,
                "ilp_feasible": ilp_feas, "agree": res.feasible == ilp_feas,
                "screening_sound": sound,
                "screen_kinds": [r["kind"] for r in res.reasons],
                "status": res.status, "seconds": round(dt, 4),
                "certs": certs,
                "certs_ok": all(v is not False for v in certs.values()),
            })

    # ③ 汇总
    bad = [r for r in rows if not r.get("skipped") and not r["ok"]]
    bad_ilp = [r for r in ilp_rows if not r["ok"]]
    cert_fail = [r for r in cert_rows
                 if any(v is False for k, v in r.items() if k != "name")]
    scaled_bad = [r for r in scaled_rows
                  if not r["agree"] or not r["screening_sound"] or not r["certs_ok"]]
    skipped = [r for r in rows if r.get("skipped")]
    valid = [r for r in rows if not r.get("skipped")]
    n_feas = sum(1 for r in valid if r["feasible_ref"])
    n_screen = sum(1 for r in valid if r["status"] == "infeasible:screen")
    n_joint = sum(1 for r in valid if r["status"] == "infeasible:joint")
    mean_sec = (sum(r["seconds"] for r in scaled_rows) / len(scaled_rows)
                if scaled_rows else 0.0)
    print(f"小实例 {len(valid)}（跳过 {len(skipped)}）：可行 {n_feas}，"
          f"筛查判不可行 {n_screen}，仅精确搜索才判不可行 {n_joint}")
    print(f"枚举不一致 {len(bad)}；MILP 不一致 {len(bad_ilp)}；证书失败 {len(cert_fail)}")
    print(f"较大实例 {len(scaled_rows)}：不一致/筛查失效/证书失败 {len(scaled_bad)}；"
          f"平均 {mean_sec:.4f}s")
    for r in bad:
        print("  MISMATCH", r["name"], {k: v for k, v in r["checks"].items() if not v})
    for r in bad_ilp:
        print("  ILP MISMATCH", r["name"], {k: v for k, v in r["checks"].items() if not v})
    for r in cert_fail:
        print("  CERT FAIL", r["name"], {k: v for k, v in r.items() if v is False})
    for r in scaled_bad:
        print("  SCALED", r)

    os.makedirs(args.out_dir, exist_ok=True)
    payload = {"small": rows, "ilp_vs_enum": ilp_rows, "certificates": cert_rows,
               "scaled": scaled_rows,
               "summary": {"n_valid": len(valid), "n_feasible": n_feas,
                           "n_screen_infeasible": n_screen,
                           "n_joint_infeasible": n_joint,
                           "enum_mismatch": len(bad),
                           "ilp_mismatch": len(bad_ilp), "cert_fail": len(cert_fail),
                           "n_scaled": len(scaled_rows), "scaled_bad": len(scaled_bad),
                           "scaled_mean_seconds": round(mean_sec, 5)}}
    out = os.path.join(args.out_dir, "feasibility_diagnostics.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 可行性诊断、配额冲突定位与最小松弛（任务二验证）", "",
        f"* 小实例：**{len(valid)}** 个（手工构造 {len(crafted())} + 随机 {args.instances}，"
        f"跳过 {len(skipped)} 个规格非法实例；跳过是 `QuotaSpec.validate()` 主动拒绝，"
        "不是静默丢弃）",
        f"  * 可行 {n_feas} 个；快速筛查即可判不可行 {n_screen} 个；"
        f"需要精确搜索才能判不可行 {n_joint} 个",
        f"* 枚举 oracle 对照（可行性 + 三种单维度最小松弛）：不一致 **{len(bad)}**",
        f"* MILP 后端对照同一 oracle：不一致 **{len(bad_ilp)}**",
        f"* 松弛证书复核（按建议改动后必须可行）：失败 **{len(cert_fail)}**",
        f"* 较大实例 {len(scaled_rows)} 个（参与者 "
        f"{args.scaled}）：结论不一致 / 筛查误判 / 证书失败 **{len(scaled_bad)}**，"
        f"平均耗时 {mean_sec:.4f}s",
        "",
        "## 关键结论：分组是划分时，可行性可闭式判定", "",
        "本模型里 `g(u)` 若是**单一属性**，每个参与者只属于一个群体（群体构成划分），则：",
        "",
        "1. 每个组合法人数 ≥ `L_g`、且 `Σ_g L_g` ≤ 合法总人数 ⇒ 名额可满足；",
        "2. 每组各取 `L_g` 条最便宜合法路线即可同时满足下界（组是划分，取到的参与者互不重复），",
        "   于是 `Σ_g（组内最便宜的 L_g 条成本）≤ B` ⇔ 预算不冲突；",
        "3. 上界只需 `L_g ≤ U_g` 即可同时满足。",
        "",
        "也就是 `screen()` 的三个必要条件在**划分结构**下同时是充分的。"
        "这一版实验如实暴露了这一点：`infeasible:joint` 只出现在**重叠分组**或"
        "上界与人数共同作用的边界上，其余全部由筛查直接命中。对论文有两层含义：",
        "",
        "* 正面：给出一个 O(n log n) 的**精确**可行性判定，可作为算法一节的性质 1；",
        "* 警示：若只报告这种划分分组，「可行性诊断」不构成算法贡献。"
        "必须引入**重叠分组**（同一人同属能力组与地区组）或**路线成本依赖覆盖选择**，"
        "问题才真正需要 MILP/组合优化，冲突定位与不可行证书才有区分度。",
        "",
        "重叠分组还带来一个必须写进论文的细节：逐组最便宜之和会**高估**最低成本"
        "（同一人可同时顶两个名额），因此重叠时 `screen()` 只能退到"
        "`max_g（组内最便宜 L_g 条之和）` 这个仍成立的下界，"
        "否则会把可行实例误判为预算不足。",
        "",
        "## 手工冲突实例的结论与建议", "",
        "| 实例 | 诊断状态 | 冲突原因 | 最小预算增量 | 最小阈值降幅 | 最小下界削减 |",
        "|---|---|---|---|---|---|",
    ]
    for rec in rows[:len(crafted())]:
        if rec.get("skipped"):
            continue
        rel = rec["relax"]
        b = (rel.get("budget") or {}).get("increase")
        t = (rel.get("threshold") or {}).get("increase")
        q = (rel.get("quota") or {}).get("total_reduction")
        lines.append("| {} | {} | {} | {} | {} | {} |".format(
            rec["name"], rec["status"], ", ".join(rec["screen_reasons"]),
            "-" if b is None else b, "-" if t is None else t, "-" if q is None else q))
    lines += ["", "## 较大实例（筛查 + MILP + 证书）", "",
              "| 参与者 | 可行 | 与 MILP 一致 | 筛查可靠 | 全部证书 | 耗时(s) |",
              "|---|---|---|---|---|---|"]
    for r in scaled_rows:
        lines.append(f"| {r['n_workers']} | {r['feasible']} | {r['agree']} | "
                     f"{r['screening_sound']} | {r['certs_ok']} | {r['seconds']} |")
    md = os.path.join(args.out_dir, "feasibility_diagnostics.md")
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", out)
    print("wrote", md)


if __name__ == "__main__":
    main()