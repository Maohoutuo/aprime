# -*- coding: utf-8 -*-
"""规模压力实验（scalability stress test）：把参与者放大到 1000/2000/5000 人。

    py -3.14 A_prime_followup\\experiments\\run_scale_stress.py
    py -3.14 A_prime_followup\\experiments\\run_scale_stress.py --workers 1000 --instances 1

用途与**边界**（必须先读）：

* 这是**合成压力测试**，`source="synthetic"`——参与者是 `make_dense_instance`
  按 32×32 网格密度放大出来的合成个体，**不是**真实人群，也不能用来外推
  "真实城市的可行率"。真实数据规模结论以 `real_scale_feasibility.md`（480 人
  T-Drive）为准，本文件只回答"诊断/求解随规模怎么长"。
* 报告构建耗时、候选数、合法人数、κ_eff、诊断耗时（枚举 vs MILP）、证书耗时、
  Python 层峰值内存。它证明的是**复杂度趋势**，不是工业级百万级压测。

口径：固定 θ、固定预算档位（满足 κ=1 下界的最低成本的倍率），只变 n_workers，
看各量如何随规模增长；用枚举节点数决定诊断后端（>20 万节点走 MILP）。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import tracemalloc
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))

import aprime  # noqa: F401,E402
from aprime import groups as G  # noqa: E402
from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.dense import make_dense_instance  # noqa: E402
from aprime.model import make_problem  # noqa: E402
from aprime.quota import (QuotaSpec, eligible_cost_map,  # noqa: E402
                          max_feasible_kappa, proportional_floors)
from aprime.solvers import gqc as GQC  # noqa: E402

OUT_JSON = os.path.join(HERE, "..", "results", "scale_stress.json")
OUT_MD = os.path.join(HERE, "..", "results", "scale_stress.md")


def _try_psutil():
    try:
        import psutil  # type: ignore
        return psutil.Process(os.getpid())
    except Exception:  # noqa: BLE001
        return None


def need_cost(prob, group_of: Dict[str, str], floors: Dict[str, int]) -> float:
    costs = eligible_cost_map(prob)
    total = 0.0
    for g, L in floors.items():
        if L <= 0:
            continue
        pool = sorted(costs[w] for w in costs if group_of.get(w) == g)
        total += float(sum(pool[:L]))
    return total


def run_one(n_workers: int, index: int, theta: float, tier: float, k: int,
            target_k: int, lams=(1.0, 0.0), n_random: int = 1) -> dict:
    proc = _try_psutil()
    rss0 = proc.memory_info().rss if proc else None
    tracemalloc.start()
    gc.collect()

    tb = time.perf_counter()
    inst = make_dense_instance(dataset="tdrive", scale="large", n_workers=n_workers,
                               source="synthetic", urban_source="synthetic",
                               index=index)
    cands = build_candidates(inst, k=k, seed=900 + index,
                             lams=lams, n_random=n_random)
    build_time = time.perf_counter() - tb
    _, peak_build = tracemalloc.get_traced_memory()

    base = make_problem(inst, cands,
                        APrimeConfig(theta=theta, k_cand=k, budget=1e12,
                                     budget_kind="steps"))
    group_of = G.capability_groups(base, scheme="value")
    share = dict(G.group_shares(group_of))
    floors_full = proportional_floors(share, target_k, 1.0)
    need = need_cost(base, group_of, floors_full)
    budget = need * tier if need > 0 else base.budget
    prob = make_problem(inst, cands,
                        APrimeConfig(theta=theta, k_cand=k, budget=budget,
                                     budget_kind="steps"))

    t0 = time.perf_counter()
    kap = max_feasible_kappa(prob, group_of, target_k, share=share)
    kappa_time = time.perf_counter() - t0

    nodes = D.enum_nodes(prob, prob.eligible)
    backend = "enum" if nodes <= 200_000 else "ilp"

    spec = QuotaSpec(lower=floors_full)
    t0 = time.perf_counter()
    diag = D.diagnose(prob, spec, group_of, explain=False)
    diag_time = time.perf_counter() - t0

    # 证书耗时：explain=True 会构造不可行/松弛证书
    t0 = time.perf_counter()
    try:
        D.diagnose(prob, spec, group_of, explain=True)
        cert_time: Optional[float] = time.perf_counter() - t0
    except Exception:  # noqa: BLE001
        cert_time = None

    t0 = time.perf_counter()
    _sel, info_g = GQC.gqc_greedy(prob, GQC.GQCParams(kappa=1.0, target_k=target_k,
                                                      min_rep=0))
    gqc_time = time.perf_counter() - t0

    _, peak_total = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss1 = proc.memory_info().rss if proc else None

    return {
        "n_workers": n_workers, "instance": index, "theta": theta, "tier": tier,
        "n_candidates": len(cands), "n_eligible": len(prob.eligible),
        "n_eligible_workers": len(prob.eligible_workers()),
        "density_per_cell": round(n_workers / (32 * 32), 3),
        "backend": backend, "enum_nodes": nodes,
        "budget": round(float(prob.budget), 2), "need": round(need, 2),
        "kappa_eff": kap, "quota_feasible": bool(diag.feasible),
        "diag_status": diag.status,
        "gqc_floor_ok": bool(info_g.get("floor_ok")),
        "build_time_s": round(build_time, 4),
        "kappa_time_s": round(kappa_time, 4),
        "diag_time_s": round(diag_time, 4),
        "cert_time_s": round(cert_time, 4) if cert_time is not None else None,
        "gqc_time_s": round(gqc_time, 4),
        "peak_py_mem_mb": round(peak_total / 1e6, 2),
        "rss_growth_mb": (round((rss1 - rss0) / 1e6, 2)
                          if (rss0 is not None and rss1 is not None) else None),
        "provenance": "synthetic-dense stress test (NOT real population)",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", default="1000,2000,5000")
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--theta", type=float, default=0.3)
    ap.add_argument("--tier", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--target-k", type=int, default=12)
    ap.add_argument("--lams", default="1.0,0.0",
                    help="stress test 候选构建的 lambda；默认减少路径搜索，仅测规模趋势")
    ap.add_argument("--n-random", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    workers_list = [int(x) for x in args.workers.split(",") if x.strip()]
    lams = tuple(float(x) for x in args.lams.split(",") if x.strip())

    rows: List[dict] = []
    for n_workers in workers_list:
        for idx in range(args.instances):
            t0 = time.perf_counter()
            try:
                rows.append(run_one(n_workers, idx, args.theta, args.tier,
                                    args.k, args.target_k, lams=lams,
                                    n_random=args.n_random))
            except Exception as exc:  # noqa: BLE001
                rows.append({"n_workers": n_workers, "instance": idx,
                             "error": repr(exc),
                             "elapsed_s": round(time.perf_counter() - t0, 3)})
            print("done n_workers=%d idx=%d (%.1fs)" % (
                n_workers, idx, time.perf_counter() - t0))
            sys.stdout.flush()

    out_json = args.out or OUT_JSON
    out_md = os.path.splitext(out_json)[0] + ".md"
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    payload = {
        "provenance": {
            "kind": "synthetic scalability stress test",
            "participants": "synthetic (dense n_workers)",
            "not_real_population": True,
            "note": "真实规模结论见 real_scale_feasibility.md（480 人 T-Drive）",
        },
        "config": {"theta": args.theta, "tier": args.tier, "k": args.k,
                   "target_k": args.target_k, "workers": workers_list,
                   "instances": args.instances, "lams": list(lams),
                   "n_random": args.n_random},
        "rows": rows,
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 规模压力实验（合成 stress test，非真实人群）", "",
        "`source=synthetic`，32×32 网格，参与者按密度放大。**这不是真实城市外推**；"
        "真实规模结论以 `real_scale_feasibility.md`（480 人 T-Drive）为准。", "",
        "θ=%.2f，预算档位=%.1f×（满足 κ=1 下界的最低成本），k=%d。" % (
            args.theta, args.tier, args.k), "",
        "| 参与者 | 候选数 | 合法人 | 后端 | 枚举节点 | 构建(s) | κ_eff(s) | "
        "诊断(s) | 证书(s) | GQC(s) | 峰值内存(MB) | 可行 | floor_ok |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        if "error" in r:
            lines.append("| %d | — | — | — | — | — | — | — | — | — | — | ERROR: %s | — |"
                         % (r["n_workers"], r["error"][:40]))
            continue
        lines.append(
            "| %d | %d | %d | %s | %d | %.4f | %.4f | %.4f | %s | %.4f | %.2f | %s | %s |" % (
                r["n_workers"], r["n_candidates"], r["n_eligible"], r["backend"],
                r["enum_nodes"], r["build_time_s"], r["kappa_time_s"],
                r["diag_time_s"],
                ("%.4f" % r["cert_time_s"]) if r["cert_time_s"] is not None else "—",
                r["gqc_time_s"], r["peak_py_mem_mb"],
                "是" if r["quota_feasible"] else "否",
                "是" if r["gqc_floor_ok"] else "否"))
    lines += ["", "## 读法", "",
              "* 看构建/诊断/证书耗时**随参与者数如何增长**，判断复杂度趋势；",
              "* 枚举节点超过 20 万时诊断走 MILP，`后端`列标明；",
              "* 峰值内存是 Python `tracemalloc` 层，不含解释器与 C 扩展的常驻开销；",
              "* 合成数据、单一 θ/预算档位，只用于看趋势，不外推可行率。"]
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", out_json)
    print("wrote", out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
