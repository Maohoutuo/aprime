# SCI 二区及以上国际论文研究方向的相关工作调研

**检索日期：2026 年 11 月 24 日**

## 重要结论先看

需要先修正此前建议中的一个关键判断：此前推荐的“LLM 多智能体 + 个性化偏好 + 公平参与者选择 + 路线协商”作为整体研究方向，已经由用户给出的第二篇论文 **MAPUS** 直接覆盖。MAPUS 的 arXiv v1 于 2026-03-25 提交，明确包含偏好感知路线生成、公平参与者选择、历史参与公平、路线协商和真实轨迹数据实验。因此，不能把这些模块的简单组合再作为一篇新论文的主要创新点。

此外，公平空间众包、在线公平选择、移动群智感知激励机制、动态任务匹配、隐私保护任务分配也都有长期且持续的相关工作。机会仍存在，但必须把新论文的贡献收窄至可区分、可验证的技术问题，并和 MAPUS 做逐项差异分析。

本调研用于确定研究空白的初筛，不等同于系统综述，也不能据此断言全球范围“无人做过”。检索覆盖 arXiv、论文页面及可访问的学术索引结果；搜索引擎对 IEEE Xplore、ACM DL 等站点的收录不完整，投稿前应继续以 DOI、出版社页面和引用网络逐条核对。

## 一、与你的两篇基础论文的直接关系

### AgentSense

- 论文：Xusen Guo 等，*AgentSense: LLMs Empower Generalizable and Explainable Web-Based Participatory Urban Sensing*。
- arXiv: [2510.19661](https://arxiv.org/abs/2510.19661)，v2 日期 2025-10-24。
- 已覆盖：经典规划器初始化、Solver/Eval/Memory 多智能体迭代、动态扰动适应、解释生成。
- 对新论文的启示：不能仅以“LLM 多智能体用于城市感知”作为新颖性；动态重规划、解释性和多智能体流程已有明确先行工作。

### MAPUS

- 论文：Xusen Guo 等，*Language-Grounded Multi-Agent Planning for Personalized and Fair Participatory Urban Sensing*。
- arXiv: [2603.24014](https://arxiv.org/abs/2603.24014)，v1 日期 2026-03-25。
- 已覆盖：偏好感知路线生成、个人满意度/PSS、公平参与人选择、历史参与次数公平、LLM 参与者代理、协调者与路线协商、T-Drive 和 Grab-Posisi 实验。
- 论文也指出参与者画像为模拟生成、LLM 存在不稳定性，并将真实画像校准、隐私保护和可行性控制列为限制。
- 对新论文的启示：不能把“硬满意度 + GQC/MRG + 候选生成”写成 MAPUS 的直接扩展而不进行基线对照。必须说明问题定义、约束、算法和保证如何与 MAPUS 的软满意度/历史参与加权机制不同，并独立证明新机制的增益。

## 二、方向逐项查新与进展判断

### 方向 A：个性化满意度硬约束 + 群体配额公平选择

**已知进展**

1. MAPUS 已把偏好路线满意度纳入目标，并设计按历史参与次数修正的公平选择。它与“个性化 + 公平”的大方向高度重合。
2. *Fair Task Assignment in Spatial Crowdsourcing*（PVLDB 2020, 13(12)）研究空间众包中的公平任务分配，是必须比较的直接先行工作。其问题对象和公平定义不一定与路线级城市感知完全相同，但足以说明公平空间任务分配并非空白。
3. *Distributed Time-Sensitive Task Selection in Mobile Crowdsensing*（arXiv:1503.06007）已经讨论异质用户的移动感知任务选择，并报告 Jain 公平性与覆盖的权衡。
4. *Auxiliary-task Based Deep Reinforcement Learning for Participant Selection Problem in Mobile Crowdsourcing*（CIKM 2020，DOI: 10.1145/3340531.3411913）把参与者选择作为多目标问题，包含公平等目标。
5. 线上公平选择和多维代表性也有通用理论进展，例如 *Diversity-Fair Online Selection*（arXiv:2504.10389，2025 提交、2026 更新），虽然不是移动感知专用。

**初步判断**

“公平参与人选择”或“偏好 + 公平”的概念层面**已有较强覆盖**。潜在空白不是再提出一个混合分数或一种比例指标，而是：

- 个体满意度作为**不可违反的硬约束**，而不是效用中的加权软项；
- 明确定义分组代表性配额与参与人能力/覆盖贡献之间的冲突；
- 在预算、路线可行、个人阈值和群体最低名额同时存在时给出可行性判据、不可行证书或近似保证；
- 证明 GQC/MRG 相对 MAPUS 历史次数公平机制在跨任务长期代表性上有可测且不可由调参复现的提升。

**风险：高。** 只有公平指标或经验型 GQC/MRG，容易被认为是 MAPUS 的小幅规则改造。必须把新问题形式化并做强基线比较。

### 方向 B：动态环境下鲁棒公平在线感知

**已知进展**

1. AgentSense 已评估七种动态扰动，包括预算变化、区域阻塞、参与人不可用、新参与人加入和恶劣天气。
2. MAPUS 附录也展示阻塞区域和优先任务扰动下的路线调整。
3. 动态移动群智感知已有大量在线匹配、稳定匹配和动态任务交易研究。例：*Matching-based Hybrid Service Trading for Task Assignment over Dynamic Mobile Crowdsensing Networks*，IEEE Transactions on Services Computing 2023，DOI: 10.1109/TSC.2023.3333832；以及 *Accelerating Stable Matching between Workers and Spatial-Temporal Tasks for Dynamic MCS*，IEEE Transactions on Mobile Computing 2025，DOI: 10.1109/TMC.2025.3610915。
4. 2026 年 arXiv 还出现了不完全信息下联邦强化学习的动态 MCS 工作，研究参与者偏好、任务完成、公平和能耗（arXiv:2605.02705）。

**初步判断**

“受扰后重规划”本身**基本不是新颖点**，AgentSense/MAPUS 已覆盖。可能的空白是把扰动升级为有定义、有保证的**不确定性模型**，例如：

- 任意至多 k 个参与者退出后的最坏情况覆盖下界；
- 预算削减或道路阻断分布下的分布鲁棒公平性；
- 连续在线任务中，长期群体配额与即时满意度约束同时满足；
- 量化重规划稳定性、路线改动成本及参与人公平债务。

**风险：中高。** 必须区别于 AgentSense 的场景式扰动实验，提出明确的随机/鲁棒模型和理论或统计保证。

### 方向 C：参与人激励与公平机制设计

**已知进展**

移动群智感知激励机制是成熟研究线，已涉及 truthful auction、budget feasibility、individual rationality、工人质量、稳定匹配、贡献奖励和公平支付。比如：

- *Privacy Preserving and Cost Optimal Mobile Crowdsensing using Smart Contracts on Blockchain*（IEEE MASS 2018 相关工作）研究真实申报与成本最优拍卖；
- *Cheating-Resilient Incentive Scheme for Mobile Crowdsensing Systems*（2017 arXiv 版本）研究抗作弊招募与支付；
- *Matching-based Hybrid Service Trading...*（IEEE TSC 2023）分析稳定性、公平性和效率；
- *Accelerating Stable Matching...*（IEEE TMC 2025）研究动态任务—工人匹配、路径规划及经济性质。

**初步判断**

激励机制方向**已有广泛研究**，但与 MAPUS 的“满意度硬约束 + 群体配额 + 路线覆盖”联合建模可能存在可细化空间。新贡献应是完整机制性质，而非只把支付接到现有算法上：真实性/近似真实性、个体理性、预算可行、覆盖近似和群体公平需要明确界定。

**风险：中高，理论门槛高。** 若无法证明机制性质，单纯实验性激励策略不足以构成强理论贡献。

### 方向 D：隐私保护的个性化公平感知

**已知进展**

隐私保护移动群智感知已研究多年：

- *Enabling Strong Privacy Preservation and Accurate Task Allocation for Mobile Crowdsensing*（SPOON，2018 arXiv 版本，曾投稿 IEEE TMC）研究保护位置/信誉信息同时进行任务分配；
- *When Crowdsensing Meets Federated Learning: Privacy-Preserving Mobile Crowdsensing System*（CrowdFL，2021 arXiv 版本）研究联邦学习、加密模型与隐私保护激励；
- *Private, Fair, and Verifiable Aggregate Statistics for Mobile Crowdsensing in Blockchain Era*（FairCrowd，2020，IEEE/CIC ICCC 2020）研究隐私、奖励公平和可验证聚合；
- 近期联邦 MCS 工作还把参与者偏好、数据本地化和任务公平纳入讨论。

**初步判断**

“差分隐私/联邦学习用于 MCS”不是空白。更窄的潜在空白是：参与人偏好阈值、路线满意度或代表性群体信息本身也属于敏感数据；如何在不上传完整轨迹/个人画像的情况下，实现可验证的路线级满意度约束和群体公平保证。

**风险：中。** 需严格定义隐私攻击面、隐私预算、效用损失和公平性泄露；仅在算法后加 DP 噪声不够。

### 方向 E：LLM 可靠性与可验证候选生成

**已知进展**

- AgentSense 已将 LLM 用于求解、评估和记忆等多智能体流程。
- MAPUS 已将 LLM 用于个人偏好路线生成、参与者代理、公平选择 tie-break 和路线协商，并用传统规划器/验证步骤处理基本可行性。
- arXiv 上也有 Conversational Crowdsensing（2024）等从 LLM、多智能体和自然语言交互角度讨论众包感知的工作。

**初步判断**

继续宣称“LLM 用于移动/城市感知”**新颖性不足**。你的实验中发现 LLM 候选不如三行覆盖贪心，反而提供了可做的研究切入点：研究“何时采纳、如何校准、如何保证 LLM 候选不会让最终解变差”。但若只把 LLM 放到候选池，贡献仍可能偏弱。需要加入候选质量预测/置信度、候选多样性、分布外偏好鲁棒性或保证最终解不劣于非 LLM 基线的安全接受机制。

**风险：中。** 适合做为公平/鲁棒算法的辅助贡献，不建议把“LLM 候选生成”单独作为唯一论文创新。

## 三、综合新颖性矩阵

| 研究点 | 相关工作成熟度 | 与 AgentSense/MAPUS 重叠 | 初步可创新空间 | 风险 |
|---|---|---|---|---|
| 一般公平参与者选择 | 高 | MAPUS 已直接覆盖 | 需改为硬约束、长期代表性和可证明联合模型 | 高 |
| 个性化路线偏好/满意度 | 高且 MAPUS 直接覆盖 | 很高 | 真正用户偏好校准、可验证硬约束、隐私保护 | 高 |
| 经典动态扰动重规划 | 高 | AgentSense、MAPUS 均覆盖 | 鲁棒最坏情况/在线长期公平保证 | 中高 |
| MCS 激励/拍卖 | 高 | 部分重叠 | 与路线级满意度及公平配额联合的机制性质 | 中高 |
| 隐私保护 MCS | 高 | MAPUS 指出画像隐私限制 | 隐私下的路线满意度与公平可验证性 | 中 |
| LLM 候选/安全决策 | 快速发展 | 两篇论文均涉及 LLM | 安全采纳、校准、可证明不劣和 OOD 鲁棒性 | 中 |

## 四、建议重构的论文方向

### 首选：可行性优先的“公平—满意度约束优化”

建议题目方向：

> **Feasibility-First Fair and Preference-Constrained Selection for Participatory Urban Sensing**

研究不再声称首创“个性化公平感知”，而是聚焦于 MAPUS 未解决的技术缺口：

1. 把每位参与人的最低满意度从加权目标改成硬可行约束；
2. 设计群体配额/最小代表性约束，并刻画与预算、覆盖、个体阈值冲突时的可行域；
3. 给出不可行证书或可解释松弛策略；
4. 提出可验证的子模/背包选择算法，并给出适用条件下的近似界；
5. 在 MAPUS、历史次数公平、Jain、公平子模选择等基线上比较。

**必须满足的投稿门槛：** 证明不是对 MAPUS 的参数替换；用相同任务与相同偏好输入复现 MAPUS；明确报告公平、满意度、覆盖和可行率的 Pareto 前沿。

### 次选：真实偏好校准与稳健选择

MAPUS 明确承认画像是模拟的。可以用真实问卷、参与者选择实验或历史出行偏好数据校准偏好模型，研究合成画像导致的分配偏差、群体不公平和 LLM 偏好幻觉。仅指出 MAPUS 用了合成画像还不够，需提出可重复的真实画像采集/校准方法，并做外部效度验证。

### 次选：隐私下可验证满意度与公平性

研究平台不获得完整偏好画像和精细轨迹，仍能验证路线满足个体阈值且群体配额公平。可以探索本地计算、安全聚合或差分隐私；明确评估隐私预算造成的覆盖/满意度损失。

## 五、必须补做的查新与实验

1. **复现 MAPUS**：至少复现公平参与人选择、个人满意度、路线协商和主要基线；公开随机种子与相同场景输入。
2. **公平定义逐项对齐**：比较 MAPUS 的历史参与次数公平、Jain 指数、选择频率方差、GQC gap、MRG 违约率。不要只挑对自己有利的单一指标。
3. **逐个拆解模块**：不含 LLM 的硬约束算法、只有 GQC、只有 MRG、硬满意度 + GQC/MRG、完整系统，控制预算和覆盖目标一致。
4. **检验公平代价**：扫预算、群体规模、能力异质性、满意度阈值和群体目标比例，报告 Pareto 曲线与不可行实例比例。
5. **统计检验**：多随机种子、95% 置信区间、配对检验和效应量。注意 MAPUS 文中报告的设置是每个配置 20 个实例，后续实验应尽可能更大规模。
6. **真实用户验证**：问卷或真实偏好数据；至少验证合成画像是否能预测真实路线选择/拒绝意愿。
7. **系统成本**：报告 LLM token、API 成本、端到端延迟、候选采纳率、验证失败率和跨模型方差。
8. **理论核验**：覆盖目标是否确实单调子模、约束形式是否满足所引用定理前提。不能把一般背包约束下的经典结论直接套用到满意度与分组配额交叉约束。

## 六、目前可确认的代表性文献

1. Guo et al., *AgentSense: LLMs Empower Generalizable and Explainable Web-Based Participatory Urban Sensing*, arXiv:2510.19661, 2025. [arXiv 页面](https://arxiv.org/abs/2510.19661)
2. Guo et al., *Language-Grounded Multi-Agent Planning for Personalized and Fair Participatory Urban Sensing* (MAPUS), arXiv:2603.24014, 2026. [arXiv 页面](https://arxiv.org/abs/2603.24014)
3. Chen et al., *Fair Task Assignment in Spatial Crowdsourcing*, PVLDB 13(12), 2020. 由 MAPUS 参考文献列出。
4. Wang et al., *Urban Sensing for Multi-Destination Workers via Deep Reinforcement Learning*, ICDE 2024, pp. 4167–4179.
5. Cheung et al., *Distributed Time-Sensitive Task Selection in Mobile Crowdsensing*, arXiv:1503.06007（需进一步核对最终发表版本）。[arXiv 页面](https://arxiv.org/abs/1503.06007)
6. Shen et al., *Auxiliary-task Based Deep Reinforcement Learning for Participant Selection Problem in Mobile Crowdsourcing*, CIKM 2020. DOI: [10.1145/3340531.3411913](https://doi.org/10.1145/3340531.3411913)
7. Qi et al., *Matching-based Hybrid Service Trading for Task Assignment over Dynamic Mobile Crowdsensing Networks*, IEEE Transactions on Services Computing, 2023. DOI: [10.1109/TSC.2023.3333832](https://doi.org/10.1109/TSC.2023.3333832)
8. Qi et al., *Accelerating Stable Matching between Workers and Spatial-Temporal Tasks for Dynamic MCS*, IEEE Transactions on Mobile Computing, 2025. DOI: [10.1109/TMC.2025.3610915](https://doi.org/10.1109/TMC.2025.3610915)
9. Ni et al., *Enabling Strong Privacy Preservation and Accurate Task Allocation for Mobile Crowdsensing* (SPOON), arXiv:1806.04057. [arXiv 页面](https://arxiv.org/abs/1806.04057)
10. Zhao et al., *When Crowdsensing Meets Federated Learning: Privacy-Preserving Mobile Crowdsensing System* (CrowdFL), arXiv:2102.10109. [arXiv 页面](https://arxiv.org/abs/2102.10109)
11. He et al., *Private, Fair, and Verifiable Aggregate Statistics for Mobile Crowdsensing in Blockchain Era*, arXiv:2007.09698. [arXiv 页面](https://arxiv.org/abs/2007.09698)
12. Dongare et al., *Federated Reinforcement Learning for Efficient Mobile Crowdsensing under Incomplete Information*, arXiv:2605.02705, 2026（提交 IEEE，尚不能视为已同行评审发表）。[arXiv 页面](https://arxiv.org/abs/2605.02705)
13. Qi et al., *Accelerating Stable Matching between Workers and Spatial-Temporal Tasks for Dynamic MCS: A Stagewise Service Trading Approach*, arXiv:2502.08386（文中列出 IEEE TMC 2025 发表信息）。[arXiv 页面](https://arxiv.org/abs/2502.08386)
14. *Diversity-Fair Online Selection*, arXiv:2504.10389，2025/2026（通用在线公平选择，不是 MCS 专用）。[arXiv 页面](https://arxiv.org/abs/2504.10389)

## 七、结论

查新结果表明，之前建议中的若干方向不能再以“尚无人做过”来表述。特别是 MAPUS 已直接覆盖个性化、公平选择、LLM 多智能体和路线协商；公平空间任务分配、动态 MCS、激励机制和隐私保护也都有成熟文献。

相对最有机会的路径是：

> **将个性化满意度与群体公平从 MAPUS 的软目标/启发式选择，推进为硬约束、可行性可判定、可验证且具有理论保证的联合优化问题。**

但这只是目前检索后识别的候选研究空白，不是已完成的新颖性证明。正式立项或投稿前，应进一步对 MAPUS 的引用文献、PVLDB/IEEE/ACM 出版社页面、Google Scholar/OpenAlex/Scopus/Web of Science 引用网络进行系统检索，并把所有比较方法在同一实验设置下复现。