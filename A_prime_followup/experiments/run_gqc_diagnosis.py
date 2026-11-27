# -*- coding: utf-8 -*-
r"""GQC 与可行性诊断的耦合：把"算法没找到"和"问题本身不可行"分开统计。

    py -3.14 experiments\run_gqc_diagnosis.py --instances 120

对每个实例：

1. 跑 `gqc_greedy`（floor 是它对公平的承诺）；
2. 用 `spec_from_gqc` 把它承诺的 `floor/ceil` 变成硬配额 `QuotaSpec`；
3. 用 `diagnostics.diagnose` 精确判定该配额下问题**是否本来就可解**。

于是四象限各有一句话：

| | 问题可行 | 问题不可行 |
|---|---|---|
| GQC 满足 floor | 正常 | 不可能（若出现说明实现有 bug） |
| GQC 违反 floor | **算法失败**，才是要改进的部分 | **问题侧不可行**，不该记在算法头上 |

另外统计 `kappa_eff < 1`（GQC 为了装进步数预算而主动放宽比例下界）的比例，
以及"若不放宽、按 κ=1 全额比例下界，问题是否仍然可行"——用来区分
"配额定义本身要价过高"与"算法没做到"。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import types
from typing import Dict, List

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "..", "aprime"))

import aprime  # noqa: F401,E402
from aprime import groups as G  # noqa: E402
from aprime.analysis import diagnostics as D  # noqa: E402
from aprime.config import APrimeConfig  # noqa: E402
from aprime.model import Candidate, SelectionProblem  # noqa: E402
from aprime.quota import QuotaSpec, spec_from_gqc  # noqa: E402
from aprime.solvers import gqc as GQC  # noqa: E402


def cand(wid: str, cells, steps: int, sat: float) -> Candidate:
    seq = [int(c) for c in cells]
    seq = seq + [seq[-1]] * max(0, steps - len(seq))
    return Candidate(wid=wid, path=tuple((c, 0, i) for i, c in enumerate(seq)),
                     cells=frozenset((int(c), 0) for c in cells), sat=float(sat))


def make_instance(rng: random.Random, n: int, budget_kind: str = "steps") -> SelectionProblem:
    cells = list(range(24))
    cands: List[Candidate] = []
    for u in range(n):
        wid = f"w{u:02d}"
        for _ in range(rng.randint(1, 3)):
            w = rng.randint(2, 6)
            cands.append(cand(wid, rng.sample(cells, w), rng.randint(2, 8),
                              round(rng.random(), 3)))
    # 预算刻意压紧：配额要选的名额数（k0）与预算买得起的条数不匹配时，
    # floor 才会真的被挤，这正是要测的"算法失败 vs 问题不可行"。
    budget = (rng.randint(max(3, n // 2), 2 * n) if budget_kind == "steps"
              else rng.randint(max(2, n // 3), max(3, n // 2)))
    cfg = APrimeConfig(theta=rng.choice([0.0, 0.2, 0.4, 0.6]),
                       theta_mode="absolute", budget_kind=budget_kind,
                       budget=float(budget))
    return SelectionProblem(instance=types.SimpleNamespace(budget=float(budget)),
                            candidates=list(cands), cfg=cfg)


def strict_spec(problem: SelectionProblem, group_of: Dict[str, str],
                k0: int) -> QuotaSpec:
    """κ=1 的**全额**比例下界（不含预算让步），用来看承诺本身要不要价过高。"""
    share = G.group_shares(group_of)
    lower = {g: int(s * k0) for g, s in share.items()}
    return QuotaSpec(lower=lower, name=f"strict(k0={k0})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=120)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows: List[dict] = []
    for i in range(args.instances):
        n = rng.randint(5, 12)
        kind = "steps" if i % 4 else "count"
        prob = make_instance(rng, n, kind)
        params = GQC.GQCParams(kappa=1.0, slack=0,
                               min_rep=1 if i % 3 == 0 else 0,
                               target_k=6 + (i % 4))
        sel, info = GQC.gqc_solve(prob, params)
        group_of = G.capability_groups(prob, scheme=params.scheme)
        spec, _, meta = spec_from_gqc(prob, params)
        floor_ok = bool(info.get("floor_ok", False))
        diag = D.diagnose(prob, spec, group_of, explain=False)
        strict = strict_spec(prob, group_of, int(meta.get("k0", 0) or 0))
        strict_diag = (D.diagnose(prob, strict, group_of, explain=False)
                       if strict.groups else None)
        rows.append({
            "i": i, "n": n, "kind": kind, "theta": prob.cfg.theta,
            "k0": info.get("k0"), "kappa_eff": info.get("kappa_eff"),
            "floor": info.get("floor"), "floor_ok": floor_ok,
            "coverage": info.get("coverage"), "gqc_gap": info.get("gqc_gap"),
            "quota_feasible": diag.feasible, "diag_status": diag.status,
            "strict_feasible": None if strict_diag is None else strict_diag.feasible,
        })

    def quad(r: dict) -> str:
        if r["floor_ok"] and r["quota_feasible"]:
            return "ok"
        if r["floor_ok"] and not r["quota_feasible"]:
            return "impossible"           # 若出现 ⇒ 实现 bug
        if not r["floor_ok"] and r["quota_feasible"]:
            return "algorithm_failure"
        return "problem_infeasible"

    counts: Dict[str, int] = {}
    for r in rows:
        counts[quad(r)] = counts.get(quad(r), 0) + 1
    relaxed = [r for r in rows if (r["kappa_eff"] or 1.0) < 0.999]
    strict_infeasible = [r for r in relaxed if r["strict_feasible"] is False]
    collapsed = [r for r in rows if (r["kappa_eff"] or 0.0) <= 0.0]
    partial = [r for r in rows if 0.0 < (r["kappa_eff"] or 0.0) < 0.999]
    exact_kappa = [r for r in rows if (r["kappa_eff"] or 0.0) >= 0.999]
    print(f"实例 {len(rows)}：{counts}")
    print(f"kappa_eff=0（配额承诺整体放弃）：{len(collapsed)}；"
          f"0<kappa_eff<1：{len(partial)}；kappa_eff=1：{len(exact_kappa)}")
    print(f"GQC 主动放宽比例下界（kappa_eff<1）：{len(relaxed)}；"
          f"其中全额下界确实不可行：{len(strict_infeasible)}")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "gqc_diagnosis.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"rows": rows, "counts": counts}, fh, ensure_ascii=False, indent=2)

    n = len(rows)
    lines = [
        "# GQC 与可行性诊断的耦合统计", "",
        f"实例 **{n}** 个（5–12 名参与者，`steps`/`count` 两种预算口径，θ∈{{0,0.2,0.4,0.6}}，"
        "`min_rep∈{0,1}`）。", "",
        "| 象限 | 含义 | 实例数 | 占比 |", "|---|---|---|---|",
        f"| 满足 floor 且问题可行 | 正常 | {counts.get('ok', 0)} | "
        f"{counts.get('ok', 0) / n:.1%} |",
        f"| 违反 floor 但问题可行 | **算法失败**（该被改进的部分） | "
        f"{counts.get('algorithm_failure', 0)} | {counts.get('algorithm_failure', 0) / n:.1%} |",
        f"| 违反 floor 且问题不可行 | **问题侧不可行**（不该记在算法头上） | "
        f"{counts.get('problem_infeasible', 0)} | {counts.get('problem_infeasible', 0) / n:.1%} |",
        f"| 满足 floor 但问题不可行 | 逻辑上不可能（出现即 bug） | "
        f"{counts.get('impossible', 0)} | {counts.get('impossible', 0) / n:.1%} |",
        "",
        "## 配额承诺本身的代价", "",
        "| κ_eff | 含义 | 实例数 | 其中全额下界确实不可行 |", "|---|---|---|---|",
        f"| = 0 | 配额承诺整体放弃（一个名额都不承诺） | {len(collapsed)} | "
        f"{sum(1 for r in collapsed if r['strict_feasible'] is False)} |",
        f"| (0, 1) | 比例下界被预算压缩 | {len(partial)} | "
        f"{sum(1 for r in partial if r['strict_feasible'] is False)} |",
        f"| = 1 | 全额比例下界 | {len(exact_kappa)} | "
        f"{sum(1 for r in exact_kappa if r['strict_feasible'] is False)} |",
        "",
        f"* `kappa_eff < 1`（GQC 为了装进预算而主动放宽比例下界）：**{len(relaxed)}/{n}**"
        f"（{len(relaxed) / n:.1%}）",
        f"* 其中「按 κ=1 全额下界确实不可行」：**{len(strict_infeasible)}/{len(relaxed) or 1}**",
        f"* `kappa_eff = 0`（配额被整体放弃）：**{len(collapsed)}/{n}**——"
        "这类实例上 `floor_ok=True` 是**空真**（没有承诺，自然没有违约），"
        "不能算作「GQC 公平性得到满足」，报告时必须单列。",
        "",
        "这两行是论文里必须写清的区分：**「配额本身要价过高」是定义问题，"
        "「算法没买到 floor」是实现问题**。以往把二者混在一个 `floor_ok` 指标里，"
        "会把定义层的不可行算成方法失败，从而系统性低估方法在真正可解实例上的表现。",
        "",
        "## 逐实例明细（前 20 条）", "",
        "| # | n | 口径 | θ | k0 | κ_eff | floor_ok | 配额可行 | 状态 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows[:20]:
        lines.append(f"| {r['i']} | {r['n']} | {r['kind']} | {r['theta']} | {r['k0']} | "
                     f"{r['kappa_eff']} | {r['floor_ok']} | {r['quota_feasible']} | "
                     f"{r['diag_status']} |")
    md = os.path.join(args.out_dir, "gqc_diagnosis.md")
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", md)


if __name__ == "__main__":
    main()
