# -*- coding: utf-8 -*-
r"""动态增量可行性诊断：规模与序列长度扩展（archive-v4 扩展）。

    py -3.14 A_prime_followup\experiments\run_incremental_diagnosis_scale.py

在 run_incremental_diagnosis.py 基础上扩展：
* 更大起始规模：n_workers = 60 / 120
* 更长时间序列：m_add = 40 / 80（每步加入 1 名参与者，共 m_add 步）
* 更多 θ：0.3 / 0.6
* 多 seed：2 个实例

每组参数跑一次完整序列，记录每步全量重算 vs 增量维护的可行性判定耗时、
κ_eff 二分耗时与判定一致性。验证增量口径的加速比是否随规模与序列长度稳定。

输出：A_prime_followup/results/incremental_diagnosis_scale.{json,md}
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "aprime"))
sys.path.insert(0, HERE)  # 复用原脚本的 run_experiment

import run_incremental_diagnosis as base  # noqa: E402

OUT_JSON = os.path.join(HERE, "..", "results", "incremental_diagnosis_scale.json")
OUT_MD = os.path.join(HERE, "..", "results", "incremental_diagnosis_scale.md")


def run_batch(n0_list: List[int], m_add_list: List[int],
              theta_list: List[float], instances: int,
              k0: int = 12, budget_tier: float = 1.0) -> List[dict]:
    rows: List[dict] = []
    for n0 in n0_list:
        for m_add in m_add_list:
            for theta in theta_list:
                for seed in range(instances):
                    try:
                        sub_rows, budget = base.run_experiment(
                            n0, m_add, theta, k0, budget_tier, seed)
                        n = len(sub_rows)
                        feas_match = sum(1 for r in sub_rows if r["feasible_match"]) / n if n else 0.0
                        kap_match = sum(1 for r in sub_rows if r["kappa_match"]) / n if n else 0.0
                        feas_speedup = [
                            r["full_tau_s"] / r["inc_tau_s"]
                            for r in sub_rows if r["inc_tau_s"] > 0]
                        kap_speedup = [
                            r["full_kappa_tau_s"] / r["inc_kappa_tau_s"]
                            for r in sub_rows if r["inc_kappa_tau_s"] > 0]
                        full_feas_mean = sum(r["full_tau_s"] for r in sub_rows) / n if n else 0.0
                        inc_feas_mean = sum(r["inc_tau_s"] for r in sub_rows) / n if n else 0.0
                        full_kap_mean = sum(r["full_kappa_tau_s"] for r in sub_rows) / n if n else 0.0
                        inc_kap_mean = sum(r["inc_kappa_tau_s"] for r in sub_rows) / n if n else 0.0
                        rows.append({
                            "n0": n0, "m_add": m_add, "theta": theta, "seed": seed,
                            "budget": round(budget, 2), "n_steps": n,
                            "feasible_match_rate": round(feas_match, 4),
                            "kappa_match_rate": round(kap_match, 4),
                            "full_feas_tau_mean": round(full_feas_mean, 6),
                            "inc_feas_tau_mean": round(inc_feas_mean, 6),
                            "feas_speedup_mean": round(sum(feas_speedup) / len(feas_speedup), 2) if feas_speedup else None,
                            "full_kappa_tau_mean": round(full_kap_mean, 6),
                            "inc_kappa_tau_mean": round(inc_kap_mean, 6),
                            "kap_speedup_mean": round(sum(kap_speedup) / len(kap_speedup), 2) if kap_speedup else None,
                        })
                        print("done n0=%d m_add=%d theta=%.1f seed=%d steps=%d "
                              "feas_match=%.2f kap_match=%.2f feas_speedup=%.1fx kap_speedup=%.1fx" % (
                                  n0, m_add, theta, seed, n, feas_match, kap_match,
                                  (sum(feas_speedup) / len(feas_speedup)) if feas_speedup else 0,
                                  (sum(kap_speedup) / len(kap_speedup)) if kap_speedup else 0))
                    except Exception as exc:  # noqa: BLE001
                        rows.append({"n0": n0, "m_add": m_add, "theta": theta,
                                     "seed": seed, "error": repr(exc)})
    return rows


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n0", default="60,120")
    ap.add_argument("--m-add", default="40,80")
    ap.add_argument("--theta", default="0.3,0.6")
    ap.add_argument("--instances", type=int, default=2)
    ap.add_argument("--k0", type=int, default=12)
    ap.add_argument("--budget-tier", type=float, default=1.0)
    args = ap.parse_args()
    n0_list = [int(x) for x in args.n0.split(",") if x.strip()]
    m_add_list = [int(x) for x in args.m_add.split(",") if x.strip()]
    theta_list = [float(x) for x in args.theta.split(",") if x.strip()]

    rows = run_batch(n0_list, m_add_list, theta_list, args.instances,
                     args.k0, args.budget_tier)

    valid = [r for r in rows if "error" not in r]
    payload = {
        "provenance": {
            "kind": "incremental diagnosis scale extension",
            "dataset": "tdrive", "scale": "small",
            "note": "增量维护 vs 全量重算：可行性判定与 kappa_eff 二分耗时对比；"
                    "扩展起始规模与序列长度，观察加速比稳定性",
        },
        "config": {"n0": n0_list, "m_add": m_add_list, "theta": theta_list,
                   "instances": args.instances, "k0": args.k0,
                   "budget_tier": args.budget_tier},
        "summary": {
            "n_configs": len(valid),
            "feas_match_rate_mean": round(
                sum(r["feasible_match_rate"] for r in valid) / len(valid), 4) if valid else 0.0,
            "kap_match_rate_mean": round(
                sum(r["kappa_match_rate"] for r in valid) / len(valid), 4) if valid else 0.0,
            "feas_speedup_mean": round(
                sum(r["feas_speedup_mean"] for r in valid if r["feas_speedup_mean"])
                / len([r for r in valid if r["feas_speedup_mean"]]), 2)
                if any(r["feas_speedup_mean"] for r in valid) else None,
            "kap_speedup_mean": round(
                sum(r["kap_speedup_mean"] for r in valid if r["kap_speedup_mean"])
                / len([r for r in valid if r["kap_speedup_mean"]]), 2)
                if any(r["kap_speedup_mean"] for r in valid) else None,
        },
        "rows": rows,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# 动态增量可行性诊断：规模与序列长度扩展（archive-v4 扩展）", "",
        "每步加入 1 名参与者，对比全量重算 vs 增量维护的可行性判定与 κ_eff 二分耗时。", "",
        f"起始规模：{n0_list}；序列长度 m_add：{m_add_list}；θ：{theta_list}；seed：0-{args.instances-1}；k0={args.k0}。", "",
        "| 起始 n0 | 序列长度 | θ | seed | 步数 | 可行性一致率 | κ_eff 一致率 | 全量可行性耗时(s) | 增量可行性耗时(s) | 可行性加速比 | 全量 κ_eff 耗时(s) | 增量 κ_eff 耗时(s) | κ_eff 加速比 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in valid:
        lines.append("| %d | %d | %.1f | %d | %d | %.2f | %.2f | %.6f | %.6f | %s | %.6f | %.6f | %s |" % (
            r["n0"], r["m_add"], r["theta"], r["seed"], r["n_steps"],
            r["feasible_match_rate"], r["kappa_match_rate"],
            r["full_feas_tau_mean"], r["inc_feas_tau_mean"],
            (f"{r['feas_speedup_mean']:.1f}x" if r["feas_speedup_mean"] else "—"),
            r["full_kappa_tau_mean"], r["inc_kappa_tau_mean"],
            (f"{r['kap_speedup_mean']:.1f}x" if r["kap_speedup_mean"] else "—")))
    lines += [
        "", "## 读法", "",
        "* 可行性一致率 / κ_eff 一致率应为 100%，验证增量口径与全量 closed_form_feasible 判定严格一致。",
        "* 加速比来自避免重复排序：全量每次可行性判定都要对每组路线重排序 O(n log n)，增量只对受影响群体做有序插入 O(|Δ| log n)，κ_eff 二分时只做前缀和查询 O(G log(1/eps))。",
        "* 若加速比随规模 n0 与序列长度 m_add 保持稳定（甚至提升），说明增量口径在更大规模下更具优势，适合动态流式场景。",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print("\nwrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
