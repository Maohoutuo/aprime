# 参考文献 DOI 核对记录（P0 / H-1）

核对日期：2026-11-25
核对方式：Crossref REST API（`api.crossref.org`）+ OpenAlex API（`api.openalex.org`），逐条以权威元数据为准。

> 结论：论文现有 5 条参考文献全部核对完毕，**其中 1 条原 DOI 记忆有误已纠正**（Sviridenko 2004），
> 其余 4 条信息与权威库一致。所有条目现已补全 DOI / 卷期 / 页码。

---

## 1. T-Drive（`\bibitem{tdrive}`）

| 字段 | 核对结果 |
|---|---|
| 标题 | T-Drive: Driving Directions Based on Taxi Trajectories |
| 作者 | Jing Yuan, Yu Zheng, Chengyang Zhang, Wenlei Xie, Xing Xie, Guangzhong Sun, Yan Huang |
| 出处 | Proceedings of the 18th SIGSPATIAL International Conference on Advances in Geographic Information Systems (ACM SIGSPATIAL GIS '10) |
| 页码 | 99–108 |
| 年份 | 2010 |
| DOI | **10.1145/1869790.1869807** |
| 来源 | Crossref `query.bibliographic`，首条命中 |
| 状态 | ✅ 一致（原文缺页码/DOI，已补） |

## 2. OpenStreetMap（`\bibitem{osm}`）

| 字段 | 核对结果 |
|---|---|
| 名称 | OpenStreetMap data |
| 发布者 | OpenStreetMap contributors |
| URL | https://www.openstreetmap.org |
| 获取日期 | 需在投稿稿中写明具体下载日期（数据类引用惯例） |
| DOI | 无（数据资源，用 URL + 访问日期规范） |
| 状态 | ✅ 格式正确；**待补**：具体下载日期与 OSM 数据快照版本 |

## 3. Nemhauser–Wolsey–Fisher 1978（`\bibitem{nemhauser}`）

| 字段 | 核对结果 |
|---|---|
| 标题 | An Analysis of Approximations for Maximizing Submodular Set Functions—I |
| 作者 | G. L. Nemhauser, L. A. Wolsey, M. L. Fisher |
| 期刊 | Mathematical Programming |
| 卷/期/页 | Vol. 14, No. 1, pp. 265–294 |
| 年份 | 1978 |
| DOI | **10.1007/BF01588971** |
| 来源 | Crossref，精确命中（同库另有 Part II，DOI 10.1007/BFb0121195，勿混用） |
| 状态 | ✅ 一致（原文缺卷期页/DOI，已补） |

## 4. Sviridenko 2004（`\bibitem{sviridenko}`）

| 字段 | 核对结果 |
|---|---|
| 标题 | A Note on Maximizing a Submodular Set Function Subject to a Knapsack Constraint |
| 作者 | Maxim Sviridenko |
| 期刊 | Operations Research Letters |
| 卷/期/页 | Vol. 32, No. 1, pp. 41–43 |
| 年份 | 2004 |
| DOI | **10.1016/S0167-6377(03)00062-2** |
| 来源 | Crossref，精确命中 |
| 状态 | ⚠️ **原记录 DOI 有误**（曾误作 `...00034-2`）；现按 Crossref 原始记录更正为 `...00062-2` |

## 5. Celis–Straszak–Vishnoi 2018（`\bibitem{celis}`）

| 字段 | 核对结果 |
|---|---|
| 标题 | Ranking with Fairness Constraints |
| 作者 | L. Elisa Celis, Damian Straszak, Nisheeth K. Vishnoi |
| 出处 | 45th International Colloquium on Automata, Languages, and Programming (ICALP 2018), LIPIcs Vol. 107 |
| 页码 | Article 28, pp. 28:1–28:15 |
| 年份 | 2018 |
| DOI | **10.4230/LIPIcs.ICALP.2018.28** |
| 来源 | OpenAlex（DOI 直接命中）；LIPIcs 不在 Crossref 收录范围，属正常 |
| 状态 | ✅ 一致（原文缺卷/文章号/DOI，已补） |

---

## 6. Calinescu–Chekuri–Pál–Vondrák 2011（新增，用于"拟阵下 1/2 vs 1−1/e"）

| 字段 | 核对结果 |
|---|---|
| 标题 | Maximizing a Monotone Submodular Function Subject to a Matroid Constraint |
| 作者 | Gruia Calinescu, Chandra Chekuri, Martin Pál, Jan Vondrák |
| 期刊 | SIAM Journal on Computing |
| 卷/期/页 | Vol. 40, No. 6, pp. 1740–1766 |
| 年份 | 2011 |
| DOI | **10.1137/080733991** |
| 来源 | OpenAlex，DOI 直接命中 |
| 用途 | 说明**任意拟阵**下 (1−1/e) 可达（continuous greedy + rounding）；与"朴素离散贪心仅 1/2"形成对照，解释本文为何不追求 1−1/e |

> **为什么补这条**：审计发现论文命题条件 3 把 (1−1/e) 归属给朴素贪心是错的。严谨的关系是——
> 任意拟阵下**最优可达** (1−1/e)（Calinescu et al. 2011），但需要 continuous greedy；
> 本文用的**朴素离散贪心**在一般拟阵下只保证 1/2。引这条既给出 1−1/e 的正确归属，又说明本文的取舍。

---

## 需要人工补充的两项（无法由 API 自动确定）

1. **OSM 数据快照日期与版本**：数据引用规范要求 `accessed YYYY-MM-DD`，并建议记录 OSM 数据快照（Geofabrik 导出日期或 Overpass 查询时间）。
2. **目标期刊/会议模板**：不同模板的参考文献格式（数字制 vs 作者-年制）不同，需确定目标刊物后统一格式化。

## 附：正文引用覆盖检查

| 引用键 | 正文是否引用 | 处理 |
|---|---|---|
| `nemhauser` | 是（`sec_intro.tex` 第 21 行） | 保持 |
| `sviridenko` | 是（`sec_intro.tex` 第 21 行） | 保持 |
| `tdrive` | 否 → 已在 `sec_intro.tex` 提到 T-Drive 处补 `\cite{tdrive}` | 已补 |
| `osm` | 否 → 已在 `sec_experiments.tex` 数据来源处补 `\cite{osm}` | 已补 |
| `celis` | 否 → 已在 `sec_intro.tex` 群体名额约束处补 `\cite{celis}` | 已补 |

避免出现“列在参考文献但正文未引用”的条目（审稿常见质询点）。
