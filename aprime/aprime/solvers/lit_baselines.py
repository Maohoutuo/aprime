# -*- coding: utf-8 -*-
"""公平排序/配额类**文献基线**：与 QG（两阶段贪心）结构上明确不同。

``baselines.py`` 里的 MSCTA / CAF-TCA 属空间众包的任务分配方法，而论文的公平
对照一直缺一个**公平排序**一侧的外部方法。Celis et al. (ICALP 2018) 的
"ranking with fairness constraints" 是这一侧最常被引的框架，本文此前只引用
未实现。本模块补上两个可复现的实例化：

| 函数 | 文献来源 | 关键机制 | 与 QG 的区别 |
|---|---|---|---|
| ``proportional_round_robin`` | 公平排序的 round-robin / 比例轮转 | 每步从**欠额最多**的群体取边际最大者 | 不做下界预留、不做可行性诊断 |
| ``fair_greedy_quota`` | Celis et al. 2018 的配额上下界 | 密度贪心 + 逐组上/下界即时检查 | 上界靠 ``ceil`` 余量，不做闭式判定 |

**这两个基线故意不调用** ``quota.closed_form_feasible`` 与 ``max_feasible_kappa``。
它们代表"只知道要按份额分、但没有可行性诊断"的做法——正是本文要区分的对象。
若它们在某些格子上违反硬下界，那是方法本身的失败，不是实现 bug，报告时须分开。

口径限制：两者都只处理**划分**分组（每人一个组标签）。重叠分组的成员关系是
多标签，``group_of`` 传单值会丢信息，故本模块显式拒绝多标签输入。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from ..groups import group_counts, group_shares, quotas
from ..model import Candidate, SelectionProblem


def _as_single_label(group_of: Dict[str, object]) -> Dict[str, str]:
    """把 ``wid -> 组标签`` 规范成单标签；多标签输入直接报错。

    重叠分组下"该人算进哪个组"没有唯一答案，静默取一个会让基线看起来比实际好，
    所以这里选择显式失败。
    """
    out: Dict[str, str] = {}
    for wid, val in group_of.items():
        if isinstance(val, (list, tuple, set, frozenset)):
            if len(val) > 1:
                raise ValueError(
                    "文献基线只支持划分分组；%r 属于多个组 %r，"
                    "请改用 quota.MultiResourceBudget 的逐资源证书路径" % (wid, val))
            if not val:
                continue
            out[wid] = str(next(iter(val)))
        else:
            out[wid] = str(val)
    return out


def _k_target(problem: SelectionProblem, k_target: Optional[int]) -> int:
    if k_target is not None:
        return int(k_target)
    k = getattr(problem.cfg, "k_cand", None)
    if k:
        return int(k)
    return max(1, len(problem.eligible_workers()))


def _density(problem: SelectionProblem, sel: Sequence[Candidate],
             c: Candidate) -> float:
    """边际覆盖 / 成本；成本为 0 时退化为纯边际覆盖。"""
    gain = problem.marginal(sel, c)
    cost = problem.cost([c])
    return gain / cost if cost > 1e-9 else float(gain)


def proportional_round_robin(problem: SelectionProblem,
                             group_of: Dict[str, object],
                             kappa: float = 1.0,
                             k_target: Optional[int] = None,
                             ) -> Tuple[List[Candidate], dict]:
    """比例轮转（公平排序的 round-robin 基线）。

    每步选出"名额欠额最大"的群体，再从该群体的可加候选里取边际覆盖最大者。
    欠额以 ``配额 - 已选数`` 计，配额用与 GQC 相同的 ``quotas(share, k, kappa)``。
    不做下界预留、不做可行性诊断——预算不够时它只会提前停，不会降 κ。
    """
    labels = _as_single_label(group_of)
    elems = problem.eligible
    k = _k_target(problem, k_target)
    if not elems:
        return [], {"solver": "prop_round_robin", "k_target": k, "selected": 0}

    share = group_shares(labels)
    quota = quotas(share, k, kappa)
    sel: List[Candidate] = []
    used: set = set()
    cnt: Dict[str, int] = {}

    while len(sel) < k:
        avail = [c for c in elems
                 if c.wid not in used and problem.feasible(sel + [c])]
        if not avail:
            break
        groups_avail = {labels.get(c.wid) for c in avail} - {None}
        if not groups_avail:
            break
        deficits = {g: quota.get(g, 0.0) - cnt.get(g, 0) for g in groups_avail}
        # 欠额最大者优先；并列时取已选更少的组，保证确定性
        target = max(groups_avail,
                     key=lambda g: (deficits[g], -cnt.get(g, 0), str(g)))
        pool = [c for c in avail if labels.get(c.wid) == target] or avail
        best = max(pool, key=lambda c: (_density(problem, sel, c), c.sat))
        if problem.marginal(sel, best) <= 0 and len(sel) >= k:
            break
        sel.append(best)
        used.add(best.wid)
        cnt[target] = cnt.get(target, 0) + 1

    return sel, {"solver": "prop_round_robin", "k_target": k, "kappa": kappa,
                 "selected": len(sel), "quota": {g: round(q, 3) for g, q in quota.items()}}


def fair_greedy_quota(problem: SelectionProblem,
                      group_of: Dict[str, object],
                      kappa: float = 1.0,
                      k_target: Optional[int] = None,
                      upper_slack: int = 1,
                      ) -> Tuple[List[Candidate], dict]:
    """Celis 式配额贪心：密度贪心 + 逐组上下界即时检查。

    * 下界 ``floor(kappa * share_g * k)``：未满足时**只在未满足的组里选**，
      这是把"欠额优先"落到硬约束上；
    * 上界 ``ceil(kappa * share_g * k) + upper_slack``：超了就不再从该组选。

    与 ``proportional_round_robin`` 的差别是它显式维护上下界；与 QG 的差别是它
    **没有阶段 I 预留**、也不做闭式可行性判定，故预算紧张时可能满足不了下界。
    """
    labels = _as_single_label(group_of)
    elems = problem.eligible
    k = _k_target(problem, k_target)
    if not elems:
        return [], {"solver": "fair_greedy_quota", "k_target": k, "selected": 0}

    share = group_shares(labels)
    quota = quotas(share, k, kappa)
    lo = {g: int(math.floor(q)) for g, q in quota.items()}
    hi = {g: int(math.ceil(q)) + int(upper_slack) for g, q in quota.items()}

    sel: List[Candidate] = []
    used: set = set()
    cnt: Dict[str, int] = {}

    while len(sel) < k:
        pool: List[Candidate] = []
        for c in elems:
            if c.wid in used:
                continue
            g = labels.get(c.wid)
            if g is not None and cnt.get(g, 0) + 1 > hi.get(g, k):
                continue
            if not problem.feasible(sel + [c]):
                continue
            pool.append(c)
        if not pool:
            break
        unmet = [g for g in lo if cnt.get(g, 0) < lo[g]]
        if unmet:
            forced = [c for c in pool if labels.get(c.wid) in unmet]
            if forced:
                pool = forced
        best = max(pool, key=lambda c: (_density(problem, sel, c), c.sat))
        g_best = labels.get(best.wid)
        sel.append(best)
        used.add(best.wid)
        if g_best is not None:
            cnt[g_best] = cnt.get(g_best, 0) + 1

    floors_met = all(cnt.get(g, 0) >= lo[g] for g in lo)
    return sel, {"solver": "fair_greedy_quota", "k_target": k, "kappa": kappa,
                 "selected": len(sel), "floors_met": floors_met,
                 "counts": dict(group_counts(sel, labels))}
