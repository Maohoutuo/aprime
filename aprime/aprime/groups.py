# -*- coding: utf-8 -*-
"""能力分组与配额（创新点 3 的共同底座，供 `solvers/gqc.py` 与 `analysis/fairness.py` 共用）。

## 为什么按"合法路线条数"分组

`|F_u(θ)|` = 该参与者在 θ 下**还剩几条能达标的路线**，这是"个性化强度把谁挤出去"的
直接物理量：

| 组 | 含义 | 在 θ↑ 时的命运 |
|---|---|---|
| `tight`（=1） | 刚好达标，只有一条退路 | 最先被 θ 挤成"无可行路" |
| `two`（=2） | 有两条备选 | 中等 |
| `ample`（≥3） | 有余量，θ 高了也不慌 | 结构性受益者 |

按**值**分桶（而不是分位数）是刻意的：分位数在 θ 高时会把"1/1/1/2"硬切成三组，
把本来同质的"只够一条"人群拆开，反而看不出结构。值分桶的解释也更直白。

但这条理由只覆盖了**高 θ 端**。低 θ 端值分桶有一个对称的失效区：`|F_u|` 堆积在顶端
（如 medium 上 ≥3 占 82%）时 `tight`/`two` 为空，"低能力组"根本不存在。
两种失效区互补，因此提供 `scheme="adaptive"`：按 `|F_u|` 的分布形状（众数是否为最大值）
在值桶与分位桶之间自动切换，判据可先验计算。GQC 算法本身仍用 `"value"`（改组会改变算法）。

## 为什么配额按"人数份额"而不是"能力份额"

东华 CFI 型公平要求 **名额 ∝ 能力**（`{cap}_u`），这在 MCS 里等于"能者多劳多占"。
但 Day-4 实测（`results/fairness_tradeoff_tdrive_small.md`）：
* `cfi_gap` 在所有方法上都落在 **0.141–0.180**，**几乎不区分优劣**；
* 而 CFI 型 capacity 方法的 `exclusion_gap` 最大（0.139–0.240），覆盖最低。

原因是能力份额本身被 θ 扭曲过：θ 越高，"只够一条"的人越多、能力份额越集中，
按能力配额就会把**能力稀缺**放大成**代表权稀缺**。

GQC 改成 **名额 ∝ 合法池内人数份额**（一人一票的代表权），
于是要压的量也从 `cfi_gap` 换成 `gqc_gap`：

```
quota_g = |G_g ∩ 合法池| / |合法池|          （人数份额）
gqc_gap = max_g | cnt_g/|Ω| − quota_g |      （名额份额与人数份额的最大偏差）
```

**注意这两套公平观是不兼容的**（这正是创新点 3 的论点）：
GQC 会把 `gqc_gap` 压小，代价是 `cfi_gap` 变大（因为它故意不按能力分配名额）。
在论文里要明写这一点，否则会被问"为什么 GQC 的 cfi 指标变差了"。
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence

from .model import Candidate, SelectionProblem

GROUP_TIGHT = "tight"     # 值桶：|F_u| = 1；分位桶：能力排名底部 30%
GROUP_TWO = "two"         # 值桶：|F_u| = 2；分位桶：中间 40%
GROUP_AMPLE = "ample"     # 值桶：|F_u| >= 3；分位桶：顶部 30%
GROUP_ORDER = (GROUP_TIGHT, GROUP_TWO, GROUP_AMPLE)


def labels_for(n_groups: int) -> tuple[str, ...]:
    """`n_groups` 个**由低能力到高能力**排序的组标签。

    `n_groups == 3` 沿用历史标签（tight / two / ample），保证既有结果逐位可复现；
    其它档数用 ``g0..g{n-1}``，``g0`` 是最低能力档、``g{n-1}`` 是最高能力档。
    """
    if n_groups < 2:
        raise ValueError(f"n_groups 至少为 2，收到 {n_groups}")
    if n_groups == 3:
        return GROUP_ORDER
    return tuple(f"g{i}" for i in range(n_groups))


def default_edges(n_groups: int) -> tuple[float, ...]:
    """`n_groups` 档的默认分位切点（长度为 ``n_groups - 1``）。

    3 档沿用历史的 0.30/0.70（**不是**等分，好让历史结果可复现）；其它档数用等分切点，
    使"2 组 / 4 组"是**等人数分层**。
    """
    if n_groups == 3:
        return (0.30, 0.70)
    return tuple(i / n_groups for i in range(1, n_groups))


def group_order(group_of: dict[str, str]) -> tuple[str, ...]:
    """按"低能力 → 高能力"给出实际出现的组标签顺序（用于报告与遍历）。"""
    present = set(group_of.values())
    known = tuple(g for g in GROUP_ORDER if g in present)
    others = tuple(sorted(g for g in present if g not in GROUP_ORDER))
    return known + others

#: 分桶方案。
#:
#: * ``value``         —— 按 ``|F_u|`` 的值分桶（原实现，GQC 算法默认使用）；
#: * ``quantile``      —— 按 ``(|F_u|, wid)`` 排名切 30/40/30，**会切开并列**；
#: * ``quantile_tied`` —— 按**能力值**的累积分布切分，同能力者必同组。
#:
#: ``value`` 在低 θ 失效（``|F_u|`` 堆积在顶端时 ``tight``/``two`` 为空，"低能力组"不存在）；
#: ``quantile`` 在高 θ 失效（``|F_u|`` 集中在 {1,2} 时按排名硬切会把同质人群分开）。
#: 曾尝试"众数在顶端则切分位、否则切值"的逐种子自适应方案，实测其分组定义会**随种子翻转**
#: （medium θ=0.6 有 40% 种子切值桶、60% 切分位桶），指标无法跨种子平均，故已弃用。
#: ``quantile_tied`` 永不切开并列，任何格子上都有定义；退化程度由组份额如实暴露
#: （低组过小即说明该格不可判读），诊断见 ``experiments/check_grouping.py``。
GROUP_SCHEMES = ("value", "quantile", "quantile_tied", "adaptive")



def _label(n_routes: int) -> Optional[str]:
    if n_routes <= 0:
        return None          # 无合法路线 → 不在合法池里，不参与配额
    if n_routes == 1:
        return GROUP_TIGHT
    if n_routes == 2:
        return GROUP_TWO
    return GROUP_AMPLE


def capability_groups(problem: SelectionProblem,
                      workers: Optional[Sequence[str]] = None,
                      scheme: str = "value",
                      edges: Optional[Sequence[float]] = None,
                      n_groups: int = 3,
                      ) -> Dict[str, str]:
    """`wid -> 组标签`，只收录**合法池内**的人（|F_u(θ)| ≥ 1）。

    ``scheme`` 见 :data:`GROUP_SCHEMES`（四种：value / quantile / quantile_tied /
    adaptive）。同一 ``n_groups`` 下四种方案产出的**标签集合相同**，
    因此 :func:`group_shares` / :func:`group_counts` / :func:`gqc_gap` / :func:`quotas`
    无需改动。默认 ``scheme="value"``、``n_groups=3`` 与历史行为逐位一致。

    ``edges`` 控制各档的**人数比例**（长度须为 ``n_groups - 1``，递增且落在 (0,1)）；
    传 ``None`` 时取 :func:`default_edges`（3 档为历史的 0.30/0.70，其它档等分）。
    它用于"群体比例 / 群体数"敏感性实验——检验公平结论是否随分档方式翻转。

    ``n_groups`` 控制**群体数**（§7-D 的"群体数"轴）。注意：

    * ``value`` 由 ``|F_u|`` 的取值天然决定档位（1/2/≥3 三档），故**只支持 ``n_groups=3``**，
      其它档数会显式报错而不是悄悄退化；
    * ``adaptive`` 在 ``n_groups != 3`` 时直接走排名分桶（值分桶无定义）。
    """
    if scheme not in GROUP_SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; expected one of {GROUP_SCHEMES}")
    labels = labels_for(n_groups)
    if edges is None:
        edges = default_edges(n_groups)
    else:
        edges = tuple(edges)
        if len(edges) != n_groups - 1:
            raise ValueError(
                f"n_groups={n_groups} 需要 {n_groups - 1} 个分位切点，收到 {len(edges)} 个：{edges!r}")
        if any(not (0 < e < 1) for e in edges):
            raise ValueError(f"分位切点必须落在 (0,1)，收到 {edges!r}")
        if any(a >= b for a, b in zip(edges, edges[1:])):
            raise ValueError(f"分位切点必须严格递增，收到 {edges!r}")
    if scheme == "value" and n_groups != 3:
        raise ValueError(
            "scheme='value' 由 |F_u| 的取值天然分成 3 档，不支持 n_groups != 3；"
            "要做其它群体数请用 scheme='quantile' / 'quantile_tied'")
    pool = workers if workers is not None else sorted(problem.by_worker)
    caps = {w: _n_eligible(problem, w) for w in pool}
    if scheme == "adaptive":
        # 低 θ 端值分桶会把所有人塞进 ample（低组为空），此时改判排名分桶；
        # 高 θ 端排名分桶会把"1/1/1/2"硬切三组，此时保留值分桶。
        # 判据 _tie_dominated 可先验计算，不依赖任何求解结果。
        # n_groups != 3 时值分桶无定义，直接走排名分桶。
        use_quantile = (n_groups != 3) or _tie_dominated(caps)
        scheme = "quantile" if use_quantile else "value"
    if scheme == "quantile":
        return _quantile_labels(caps, edges=edges, labels=labels)
    if scheme == "quantile_tied":
        return _tie_consistent_labels(caps, edges=edges, labels=labels)
    return _value_labels(caps)


def _n_eligible(problem: SelectionProblem, wid: str) -> int:
    return sum(1 for c in problem.by_worker[wid] if problem.is_eligible(c))


def _value_labels(caps: Dict[str, int]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for w, n in caps.items():
        lab = _label(n)
        if lab is not None:
            out[w] = lab
    return out


def _quantile_labels(caps: Dict[str, int],
                     edges: Optional[Sequence[float]] = None,
                     labels: Optional[Sequence[str]] = None) -> Dict[str, str]:
    """按**排名**切档：落在第 0 段 → ``labels[0]``，落在最后一段 → ``labels[-1]``。

    3 档且用默认切点时即历史的 30/40/30（tight / two / ample）。
    并列按 wid 破平局，因此同能力的人可能跨两个档——这正是"杂质率"要衡量的东西。
    """
    labels = tuple(labels) if labels is not None else GROUP_ORDER
    edges = tuple(edges) if edges is not None else default_edges(len(labels))
    feas = sorted((w for w, n in caps.items() if n >= 1), key=lambda w: (caps[w], w))
    total = len(feas)
    out: Dict[str, str] = {}
    for i, w in enumerate(feas):
        q = i / max(1, total)
        idx = 0
        while idx < len(edges) and q >= edges[idx]:
            idx += 1
        out[w] = labels[min(idx, len(labels) - 1)]
    return out


def _tie_consistent_labels(caps: Dict[str, int],
                           edges: Optional[Sequence[float]] = None,
                           labels: Optional[Sequence[str]] = None) -> Dict[str, str]:
    """按**能力值**的累积质量切分，**同一能力值绝不拆到不同组**。

    单个值的归属由它覆盖的累积区间决定：

    * 累积区间触及最高分位（``after >= edges[-1]``）→ 最高档 ``labels[-1]``；
    * 完全位于最低分位之下（``before <= edges[0]``）→ 最低档 ``labels[0]``；
    * 其余 → 按累积区间**起点**落在第几段决定（``labels[k]``，``k = #{e <= before}``）。

    三档时第三条恰好总落在 ``labels[1]``（``two``），与历史实现逐位一致。

    这样"并列质量"归到**上层**：medium θ=0 时 82% 的人同处最高能力值，
    他们整体进最高档，严格更低的那 18% 进最低档——两侧都非空且不同能力，
    正是"低能力 vs 高能力"该有的比较。代价是组份额可能严重不均，
    这恰是如实暴露"该格能力无分化"的方式。
    """
    labels = tuple(labels) if labels is not None else GROUP_ORDER
    edges = tuple(edges) if edges is not None else default_edges(len(labels))
    vals = [n for n in caps.values() if n >= 1]
    if not vals:
        return {}
    total = len(vals)
    hist: Dict[int, int] = {}
    for v in vals:
        hist[v] = hist.get(v, 0) + 1
    bucket_of: Dict[int, str] = {}
    cum = 0
    for v in sorted(hist):
        before = cum / total
        after = (cum + hist[v]) / total
        if after >= edges[-1]:
            idx = len(labels) - 1
        elif before <= edges[0]:
            idx = 0
        else:
            idx = sum(1 for e in edges if e <= before)
            idx = min(idx, len(labels) - 1)
        bucket_of[v] = labels[idx]
        cum += hist[v]
    return {w: bucket_of[n] for w, n in caps.items() if n >= 1}


def _tie_dominated(caps: Dict[str, int]) -> bool:
    """众数能力值是否**等于最大能力值**（能力堆积在顶端）。

    若成立，值分桶会把所有人塞进 `ample`（低组为空），此时应改判为排名分桶。
    典型：medium 网格 θ≤0.4 时 ``|F_u|`` 全部 ≥3。
    """
    vals = [n for n in caps.values() if n >= 1]
    if not vals:
        return False
    cnt: Dict[int, int] = {}
    for v in vals:
        cnt[v] = cnt.get(v, 0) + 1
    modal = max(cnt.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return modal == max(vals)


def group_shares(group_of: Dict[str, str]) -> Dict[str, float]:
    """合法池内各组的人数份额（和为 1；池空则返回空字典）。

    顺序为"低能力 → 高能力"（见 :func:`group_order`）。历史三档标签下与旧实现逐位一致，
    但不再丢弃非三档的标签（``g0..g{n-1}``）——旧实现按 ``GROUP_ORDER`` 过滤，
    会把其它档数的组静默丢掉，导致份额和不为 1。
    """
    if not group_of:
        return {}
    total = float(len(group_of))
    cnt: Dict[str, int] = {}
    for g in group_of.values():
        cnt[g] = cnt.get(g, 0) + 1
    return {g: cnt[g] / total for g in group_order(group_of)}


def group_counts(sel: Sequence[Candidate], group_of: Dict[str, str]) -> Dict[str, int]:
    cnt: Dict[str, int] = {}
    for c in sel:
        g = group_of.get(c.wid)
        if g is not None:
            cnt[g] = cnt.get(g, 0) + 1
    return cnt


def quotas(share: Dict[str, float], k: int, kappa: float = 1.0) -> Dict[str, float]:
    """目标名额数 `κ·share_g·k`（不取整，取整交给调用方）。"""
    return {g: kappa * s * k for g, s in share.items()}


def gqc_gap(sel: Sequence[Candidate], group_of: Dict[str, str]) -> float:
    """名额份额与人数份额的最大偏差。池空 / 未选出任何合法元素时返回 0。"""
    if not sel or not group_of:
        return 0.0
    share = group_shares(group_of)
    cnt = group_counts(sel, group_of)
    total = sum(cnt.values())
    if total <= 0:
        return 0.0
    return max((abs(cnt.get(g, 0) / total - s) for g, s in share.items()), default=0.0)


def grouping_is_degenerate(group_of: Dict[str, str]) -> bool:
    """分组是否退化到**少于两档**——此时 :func:`gqc_gap` 恒为 0 且无信息量。

    这不是"完全公平"，而是"没有可比较的组"：只剩一档时人数份额与选中份额
    双方都是 100%，差值必然是 0。用 0 去论证"公平"会把指标退化当成结论。

    这是实测中反复踩到的坑：``scheme="value"`` 在 θ 较松时会让几乎所有人
    都落进 ``ample``，于是**基线恒为 0、任何使分组分化的改动都显得"抬高差距"**。
    比较两组数据源的差距前，必须先对两边都跑一遍本函数。
    """
    return len(set(group_of.values())) < 2


def min_gap_floor(group_sizes: Dict[str, int], n_sel: int) -> float:
    """给定组规模与选中条数，:func:`gqc_gap` 的**结构性下限**（整数分配下的最小偏差）。

    名额是整数，所以即使算法完美，份额也凑不齐：某组占 1/60=1.67%、本次共选 5 条，
    它只能拿 0 或 1 条（0% 或 20%），最小偏差就是 1.67%。这个下限**与算法无关**，
    只由"组规模 × 选中数"决定。

    实测偏差 = 下限 + 算法超额。不做这个拆分，就会把"组规模变偏斜抬高下限"
    误读成"算法更不公平"（见 ``experiments/diagnose_gqc_gap.py``）。

    组只有三档、``n_sel`` 通常 4–29，枚举 ``O(n_sel²)`` 足够，不需要 LP。
    """
    total = sum(group_sizes.values())
    if total <= 0 or n_sel <= 0:
        return 0.0
    ids = [g for g in group_sizes if group_sizes[g] > 0]
    if not ids:
        return 0.0
    share = {g: group_sizes[g] / total for g in ids}
    best = float("inf")
    ranges = [range(0, min(group_sizes[g], n_sel) + 1) for g in ids]
    for alloc in itertools.product(*ranges):
        if sum(alloc) != n_sel:
            continue
        dev = max((abs(alloc[i] / n_sel - share[ids[i]]) for i in range(len(ids))),
                  default=0.0)
        if dev < best - 1e-12:
            best = dev
    return 0.0 if best == float("inf") else float(best)
