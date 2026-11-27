# -*- coding: utf-8 -*-
r"""合成偏好总体：有明确生成机制的 DGP + φ 代理量的**恢复验证**。

    # 1) 只看 φ̂ 能否恢复真异质性（不建实例，秒级）
    py -3.14 experiments/gen_pref_population.py --mode recover

    # 2) 再把合成总体灌进下游指标，检验结论对异质性的稳定性
    py -3.14 experiments/gen_pref_population.py --mode downstream

================================================================================
口径声明（写进论文时必须原样保留，不得改写）
================================================================================
**这是合成数据，不是偏好调查数据。** 本脚本产出的 ``p_u`` 由下列生成机制抽样得到，
没有经过任何问卷、访谈或众包采集，也没有伦理审批。因此：

* **可以主张**：「在具有明确生成机制、异质性参数 κ 可调的合成总体上，
  φ 代理量 φ̂ 随 κ 单调变化（可恢复）；论文依赖的结论在该总体族上稳定。」
* **不能主张**：「使用了真实用户偏好」「已用调查数据标定」「结论对真实人群成立」。
* 若审稿人问"数据从哪来"，唯一正确的回答是"合成，生成机制见本文件"。

DGP（潜类 Dirichlet）
---------------------
1. 参与者以概率 π_k 属于潜类 k（K=5，类的**均值向量**沿用
   ``mapus.profiles.ARCHETYPES`` 的手写向量——**这仍是设计选择，不是观测值**）；
2. 给定类别，``p_u ~ Dirichlet(μ_k · κ)``。

κ 是**集中度参数**，是本脚本唯一真正的"异质性旋钮"：

* κ 很小（≈1）→ Dirichlet 高度分散，个体偏好远离类均值，人群异质，φ̂ 低；
* κ 很大（≈500）→ 个体偏好紧贴类均值，若类均值同向则人群同质，φ̂ 高。

这比原实现的 ``jitter``（对向量逐分量均匀扰动后归一化）好在：κ 的几何含义明确
（Dirichlet 精度），且能被 φ̂ 反向恢复——这就是本脚本第 1 步要验证的东西。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import types
from statistics import mean
from typing import Dict, List, Optional, Sequence

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

from aprime.analysis.preference import pref_concentration  # noqa: E402
from aprime.candidates import build_candidates  # noqa: E402
from aprime.dense import make_dense_instance  # noqa: E402
from mapus.data.instances import MapusInstance  # noqa: E402
from mapus.profiles import ARCHETYPES, ParticipantProfile  # noqa: E402
from run_pref_mixture_sensitivity import _run  # noqa: E402

#: 潜类均值向量：**沿用 ARCHETYPES 的手写值**。它们依旧没有调查数据支撑，
#: 本脚本改变的是"个体如何围绕类均值分布"（从无依据的 jitter 换成可恢复的 κ），
#: 不是"类均值从哪来"。这一点必须在论文里分开讲，不能混为一谈。
CLASS_MEANS: Dict[str, tuple] = {k: tuple(v["pref"]) for k, v in ARCHETYPES.items()}

DEFAULT_KAPPA_GRID = "1,2,5,10,25,50,100,200,500"

CLASS_SHARES: Dict[str, Dict[str, float]] = {
    "uniform": {k: 1.0 / len(CLASS_MEANS) for k in CLASS_MEANS},
    # 与 PREF_MIXTURES["calibrated_bj2022"] 一致：第二产业就业占比来自北京统计年鉴
    "calibrated_bj2022": {
        "eco_enthusiast": 0.2090, "city_dweller": 0.2090,
        "industrial_worker": 0.1640, "community_helper": 0.2090,
        "explorer": 0.2090,
    },
}


def _shares(name: str) -> Dict[str, float]:
    if name not in CLASS_SHARES:
        raise SystemExit("未知 class_shares=%r（可选 %r）" % (name, list(CLASS_SHARES)))
    return CLASS_SHARES[name]


def sample_prefs(n: int, kappa: float, shares: Dict[str, float],
                 seed: int) -> List[tuple]:
    """按潜类 Dirichlet 抽 n 条偏好向量，返回 [(class, pref), ...]。"""
    names = [k for k in CLASS_MEANS if shares.get(k, 0) > 0]
    w = [shares[k] for k in names]
    rng = random.Random(seed * 7919 + 11)
    nprng = np.random.default_rng(seed * 104729 + 3)
    out: List[tuple] = []
    for _ in range(n):
        c = rng.choices(names, weights=w, k=1)[0]
        alpha = np.asarray(CLASS_MEANS[c], dtype=np.float64) * float(kappa)
        out.append((c, nprng.dirichlet(alpha)))
    return out


def phi_of(prefs: Sequence[np.ndarray]) -> dict:
    """用论文自己的估计量算 φ̂（复用 ``pref_concentration``，保证口径一致）。"""
    fake = {("u%04d" % i): types.SimpleNamespace(pref=p) for i, p in enumerate(prefs)}
    return pref_concentration(fake)


def tv_mean(prefs: Sequence[np.ndarray]) -> float:
    """平均两两全变差距离：真异质性的直接度量（φ̂ 应当能反映它）。"""
    m = np.asarray(prefs, dtype=np.float64)
    m = m / m.sum(axis=1, keepdims=True)
    n = len(m)
    if n < 2:
        return 0.0
    tot, cnt = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += 0.5 * float(np.abs(m[i] - m[j]).sum())
            cnt += 1
    return tot / cnt if cnt else 0.0


def build_dgp_profiles(inst, kappa: float, shares: Dict[str, float],
                       seed: int) -> Dict[str, ParticipantProfile]:
    """把 DGP 抽出的偏好包成 ParticipantProfile（描述字段为合成填充，不进目标函数）。"""
    rng = random.Random(seed * 31337 + 17)
    pairs = sample_prefs(len(inst.workers), kappa, shares, seed)
    out: Dict[str, ParticipantProfile] = {}
    for w, (cls, pref) in zip(inst.workers, pairs):
        out[w.wid] = ParticipantProfile(
            wid=w.wid,
            gender=rng.choice(["male", "female", "non-binary"]),
            age=rng.randint(18, 75),
            age_group=rng.choice(["young", "middle_aged", "senior"]),
            economic_status=rng.choice(["poor", "low", "middle", "high", "wealthy"]),
            hobbies=rng.sample(ARCHETYPES[cls]["hobbies"], k=2),
            archetype="synthetic_dgp:%s" % cls,
            description="synthetic DGP (Dirichlet, NOT survey data)",
            pref=np.asarray(pref, dtype=np.float64),
            speed=float(inst.meta.get("cells_per_step", 1)),
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both",
                    choices=("recover", "downstream", "both"))
    ap.add_argument("--kappa-grid", default=DEFAULT_KAPPA_GRID)
    ap.add_argument("--class-shares", default="uniform",
                    choices=tuple(CLASS_SHARES))
    ap.add_argument("--dataset", default="tdrive")
    ap.add_argument("--scale", default="small")
    ap.add_argument("--n-workers", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--thetas", default="0.0,0.3,0.6")
    ap.add_argument("--budget", type=float, default=80.0)
    ap.add_argument("--out-dir", default="results/pref_dgp")
    args = ap.parse_args()

    kappas = [float(x) for x in args.kappa_grid.split(",") if x]
    thetas = [float(t) for t in args.thetas.split(",") if t]
    shares = _shares(args.class_shares)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = "%s%d" % (args.scale, args.n_workers)

    payload: dict = {
        "generator": "latent_class_dirichlet",
        "class_means_source": "mapus.profiles.ARCHETYPES（手写，非观测）",
        "class_shares": args.class_shares,
        "shares": shares,
        "kappa_grid": kappas,
        "dataset": args.dataset, "scale": args.scale,
        "n_workers": args.n_workers, "seeds": args.seeds,
        "thetas": thetas, "budget": args.budget,
        "disclaimer": ("合成数据。无问卷/访谈/众包采集，无伦理审批。"
                       "不得表述为真实用户偏好或调查标定结果。"),
    }
    lines: List[str] = [
        "# 合成偏好总体：DGP 与 φ̂ 恢复验证", "",
        "> **口径声明**：本文件所有 `p_u` 均为**合成数据**（潜类 Dirichlet 抽样），",
        "> 未经任何问卷/访谈/众包采集，无伦理审批。可主张「φ̂ 在已知真值下可恢复」，",
        "> 不可主张「使用了真实用户偏好」或「已用调查数据标定」。", "",
        "潜类均值沿用 `mapus.profiles.ARCHETYPES` 的手写向量（**这仍是设计选择**）；",
        "本文件改变的是个体围绕类均值的分布方式：从无依据的 `jitter` 换成语义明确的",
        "Dirichlet 集中度 κ。", "",
    ]

    # ------------------------------------------------ 1. φ̂ 恢复
    if args.mode in ("recover", "both"):
        rows = []
        for kappa in kappas:
            phis, tvs, tops, ents = [], [], [], []
            for seed in range(args.seeds):
                prefs = [p for _, p in sample_prefs(args.n_workers, kappa, shares, seed)]
                est = phi_of(prefs)
                phis.append(est["phi_cos"])
                tops.append(est["top1_share"])
                ents.append(est["entropy_norm"])
                tvs.append(tv_mean(prefs))
            rows.append({
                "kappa": kappa,
                "phi_cos": round(mean(phis), 4),
                "top1_share": round(mean(tops), 4),
                "entropy_norm": round(mean(ents), 4),
                "tv_mean": round(mean(tvs), 4),
            })
        payload["recovery"] = rows

        # 单调性：κ ↑ 应使 φ̂ ↑、TV ↓
        phi_seq = [r["phi_cos"] for r in rows]
        tv_seq = [r["tv_mean"] for r in rows]
        phi_mono = all(phi_seq[i] < phi_seq[i + 1] for i in range(len(phi_seq) - 1))
        tv_mono = all(tv_seq[i] > tv_seq[i + 1] for i in range(len(tv_seq) - 1))
        sp_phi = sp_tv = None
        try:
            from scipy import stats  # type: ignore
            sp_phi = float(stats.spearmanr(kappas, phi_seq).statistic)
            sp_tv = float(stats.spearmanr(kappas, tv_seq).statistic)
        except Exception:
            pass
        payload["recovery_checks"] = {
            "phi_strictly_increasing_in_kappa": phi_mono,
            "tv_strictly_decreasing_in_kappa": tv_mono,
            "spearman_rho_kappa_phi": sp_phi,
            "spearman_rho_kappa_tv": sp_tv,
            "phi_range": [min(phi_seq), max(phi_seq)],
            "tv_range": [min(tv_seq), max(tv_seq)],
        }

        lines += ["## 1. φ̂ 能否恢复真异质性（关键：这是本路线唯一能主张的验证）", "",
                  "| κ (Dirichlet 精度) | φ̂ = phi_cos | top1_share | entropy_norm | 真异质性 TV均值 |",
                  "|---:|---:|---:|---:|---:|"]
        for r in rows:
            lines.append("| %g | %.4f | %.4f | %.4f | %.4f |" % (
                r["kappa"], r["phi_cos"], r["top1_share"],
                r["entropy_norm"], r["tv_mean"]))
        lines += ["",
                  "**单调性检验**：κ 增大时 φ̂ %s；真异质性（TV 均值）%s。" % (
                      "严格单调递增 ✅" if phi_mono else "**未严格单调** ❌",
                      "严格单调递减 ✅" if tv_mono else "**未严格单调** ❌"),
                  ("Spearman ρ(κ, φ̂) = %s；ρ(κ, TV) = %s。" % (
                      "—" if sp_phi is None else "%.3f" % sp_phi,
                      "—" if sp_tv is None else "%.3f" % sp_tv)),
                  "",
                  "若两项单调性都成立，则 φ̂ 是有序的（可在论文中按要求使用其**序**），"
                  "但**绝对值仍不等于 φ**（凸组合的几何平均效应），不要写 `φ = φ̂`。" if
                  (phi_mono and tv_mono) else
                  "**单调性未通过。** 若失败只出现在 κ 较大的端点（相邻格取值持平），"
                  "通常是**有限样本饱和**：κ→大时个体偏好贴紧类均值，总体只剩类间差异，"
                  "φ̂ 触到由类均值相似度决定的上限（本数据约 0.72），n 太小时分辨率不足。"
                  "加大 `--n-workers` 再跑一次确认；若加大后仍不单调，则 φ̂ 不可用作代理，"
                  "相关结论必须降级。",
                  ""]

    # ------------------------------------------------ 2. 下游稳定性
    n_worse_gqc = None
    pss_span = None
    if args.mode in ("downstream", "both"):
        base_by_seed = {}
        for seed in range(args.seeds):
            base_by_seed[seed] = make_dense_instance(
                args.dataset, args.scale, n_workers=args.n_workers, seed=seed, index=0)

        drows = []
        for kappa in kappas:
            for seed in range(args.seeds):
                b = base_by_seed[seed]
                inst = MapusInstance(base=b.base, urban=b.urban,
                                     profiles=build_dgp_profiles(b, kappa, shares, seed),
                                     setting=b.setting, task_index=0)
                cands = build_candidates(inst, k=8, seed=seed,
                                         lams=(1.0, 0.5, 0.0), n_random=2)
                for theta in thetas:
                    cell = _run(inst, cands, theta, args.budget)
                    cell.update({"kappa": kappa, "seed": seed,
                                 "mean_sat_pool": round(mean(c.sat for c in cands), 4)})
                    drows.append(cell)
            sub = [r for r in drows if r["kappa"] == kappa]
            print("[κ=%g] PSS %.3f | cov %.1f | gap %.4f→%.4f | MRG %s" % (
                kappa, mean(r["sat_sel"] for r in sub),
                mean(r["coverage_a"] for r in sub),
                mean(r["gap_a"] for r in sub), mean(r["gap_gqc"] for r in sub),
                "/".join(sorted({r["mrg_state"] for r in sub}))))
        payload["downstream"] = drows

        lines += ["## 2. 下游指标对 κ 的稳定性", "",
                  "| κ | 平均 PSS（被选中） | 覆盖 A′ | `gqc_gap`(A′) | `gqc_gap`(GQC) | "
                  "GQC 未变差 | θ 违规 | MRG 绑定率 |",
                  "|---:|---:|---:|---:|---:|---|---:|---:|"]
        for kappa in kappas:
            sub = [r for r in drows if r["kappa"] == kappa]
            if not sub:
                continue
            n_noworse = sum(1 for r in sub
                            if r["gap_gqc"] - r["gap_a"] <= 1e-4)
            n_bind = sum(1 for r in sub if r["mrg_state"] == "激活且绑定")
            viol = sum(r["theta_violations"] for r in sub)
            lines.append("| %g | %.4f | %.1f | %.4f | %.4f | %d/%d | %d | %.0f%% |" % (
                kappa, mean(r["sat_sel"] for r in sub),
                mean(r["coverage_a"] for r in sub),
                mean(r["gap_a"] for r in sub), mean(r["gap_gqc"] for r in sub),
                n_noworse, len(sub), viol, 100.0 * n_bind / len(sub)))

        # 判读：哪些量随 κ 移动
        spans = {}
        for key in ("sat_sel", "coverage_a", "gap_a", "gap_gqc"):
            vals = [mean(r[key] for r in drows if r["kappa"] == k) for k in kappas]
            spans[key] = round(max(vals) - min(vals), 4)
        payload["downstream_spans"] = spans
        gaps_pp = [r["gap_gqc"] - r["gap_a"] for r in drows]
        n_worse = sum(1 for x in gaps_pp if x > 1e-4)
        lines += ["",
                  "**跨 κ 极差**：PSS %.4f、覆盖 %.1f 格、`gqc_gap`(A′) %.4f。" % (
                      spans["sat_sel"], spans["coverage_a"], spans["gap_a"]),
                  "",
                  "* GQC 相对 A′：%d/%d 格改善或持平，%d 格变差（最大变差 %+.4f）。" % (
                      len(gaps_pp) - n_worse, len(gaps_pp), n_worse,
                      max(gaps_pp) if gaps_pp else 0.0),
                  "* `gqc_gap` 的**绝对量级随 κ 移动**，故只能作为条件性结论报告。",
                  ""]

    # ------------------------------------------------ 3. 结论边界
    lines += ["## 3. 这条路线能主张什么、不能主张什么", "",
              "**能主张**", "",
              ("* φ 代理量在**已知生成机制**下通过了本次单调恢复检验（Spearman ρ="
               "%.3f）；只能主张序关系，不能写 `φ = φ̂`。" %
               (payload.get("recovery_checks", {}).get("spearman_rho_kappa_phi") or 0.0)
               if payload.get("recovery_checks", {}).get("phi_strictly_increasing_in_kappa")
               else "* φ 代理量未通过本次严格单调检验；只能报告 Spearman 相关，"
                    "不能主张可靠恢复。"),
              ("* GQC 相对 A′ 在全部下游格均改善或持平（%d/%d）。" %
               (len(gaps_pp) - n_worse, len(gaps_pp)) if n_worse == 0 else
               "* GQC 相对 A′ 并非总是改善：%d/%d 格改善或持平，%d 格变差（最大变差 %+.4f）；"
               "必须报告例外，不能写成普遍方向性结论。" %
               (len(gaps_pp) - n_worse, len(gaps_pp), n_worse,
                max(gaps_pp) if gaps_pp else 0.0)),
              "* `gqc_gap` 的**绝对量级随 κ 移动**，故只能作为条件性结论报告。",
              "",
              "**不能主张**", "",
              "* 不能写「使用真实用户偏好」「调查标定」「对真实人群成立」。",
              "* 不能消除审稿人对「类均值（ARCHETYPES）无数据支撑」的质疑——"
              "本脚本只换了**类内分布**，没有换**类均值来源**。",
              "* 不能替代真实的陈述性偏好调查（stated preference）。",
              "",
              "**要真正解决，仍需**：（1）居民出行/活动调查 → 类份额；（2）环境态度"
              "潜类调查 → 类均值与 κ；（3）伦理审批 + 问卷。在此之前，本节是"
              "**可复现性改进**，不是**数据来源的替代**。", ""]

    md = os.path.join(args.out_dir, "pref_dgp_%s_%s.md" % (tag, args.mode))
    js = os.path.join(args.out_dir, "pref_dgp_%s_%s.json" % (tag, args.mode))
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    with open(js, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print("\n".join(lines[:60]))
    print("\nwrote %s\nwrote %s" % (js, md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())