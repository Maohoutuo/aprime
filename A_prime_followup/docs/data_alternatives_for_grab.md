# Grab-Posisi 的替代数据集：结论与当前落地方案

**结论先说**：Grab-Posisi **没有同构替代品**（官方轨迹 + 13 项道路/POI 属性 + 订单语义均未公开），
但**每一半都有可复现替代**，且本轮已把其中关键的一份真正下载落地。论文按"分层替代 + 如实标注"处理，
不等待 Grab 邮件回复也能推进。

---

## 一、Grab-Posisi 被拆成三层（问题在于很少人明确区分）

| 层 | 原用途 | 有无公开替代 |
|---|---|---|
| **L1 稠密 GPS 轨迹** | 参与者位置流 | ✅ 多份可得 |
| **L2 道路/POI 属性** | 城市属性、任务可达性 | ✅ 可**重建**（比私有表更可复现） |
| **L3 叫车/订单语义**（接单、渠道 A/B/C、拒单） | worker–task 匹配语义 | ⚠️ **无公开同构替代**，仅有近似 |

---

## 二、L1 稠密轨迹：候选与实际状态

| # | 数据集 | 规模 / 采样 | 许可 | 可达性（实测） | 结论 |
|---|---|---|---|---|---|
| **A1** | **GeoLife 1.3**（MSRA） | 182 用户 / 17,621 轨迹 / 91% 为 1–5 s 稠密 | MS 学术使用 | 已在库（`data/geolife/geolife_norm.txt.gz`） | ✅ **已用**，作第二份真实轨迹 |
| **A2** | **Porto Taxi**（ECML/PKDD 2015） | 442 出租 / **1,710,671 行程** / OD + 时间戳（Figshare 版） | **CC BY 4.0** | ✅ **已下载**（6.2 MB/s，26 s，MD5 已核验） | ✅ **新增第三份真实移动性来源** |
| A3 | T-Drive | 8,560 车 / 214 万点 / 15 min | 需引用 | 已在库 | ✅ 主数据源 |
| A4 | CrowdSenSim 卢森堡 | 2000 agents / 分钟级 | GPLv3（代码） | 已在本地（VM） | ⚠️ 人群是模拟的，不可当真实数据 |
| A5 | Rome taxi / SF taxi（CRAWDAD） | 数百车 / 秒级 | 需注册 | 未实测 | 可选，优先级低 |
| A6 | DiDi GAIA / 成都 DiDi | OD 级 | **申请制** | 未获得 | ⚠️ 与 Grab 同样面临审批周期 |

> **重要更正**：上次记录"Porto 拿不到"是因为走 UCI 静态 ZIP（限速 19.4 KB/s 且不支持 Range）。
> 本轮改走 **Figshare 镜像**（`ndownloader.figshare.com/files/22677902`），26 秒下完 165.3 MiB。
> **UCI 可达 ≠ 工程不可得，换托管源即可。**

### 但必须如实说明：Figshare 版缺什么

| 字段 | UCI 原始 ZIP | Figshare 镜像 |
|---|---|---|
| `taxi_id` / `timestamp` / 起终点 | ✅ | ✅ |
| **完整 15 秒 POLYLINE** | ✅ | ❌ **仅起终点** |
| `CALL_TYPE`（A/B/C 渠道） | ✅ | ❌ |
| `ORIGIN_CALL` / `ORIGIN_STAND` | ✅ | ❌ |

因此 Porto 当前**只能**支撑：真实出租车 OD 分布、参与者规模、空间覆盖、跨源一致性验证。
**不能**支撑：完整路线快照级实验、叫车渠道公平分析。
论文必须标为 `porto(real, OD-only, CC-BY-4.0)`，不得写成"完整轨迹复现"。

---

## 三、L2 属性层：已重建，且比私有表更可复现

| # | 来源 | 可达性 | 覆盖 Grab-Posisi 的属性 |
|---|---|---|---|
| **B1** | **OSM + OSMnx** | 免费 | 道路等级、单/双向、车道数、`maxspeed`、交叉口密度、人行道/自行车道、路段长度 |
| **B2** | **Overture Maps Places** | HTTP 200（S3 GeoParquet，1 亿+ POI） | POI 密度、类别占比（植被/工业/教育/居住/治安） |
| B3 | Foursquare OS Places | 端点 401 | 备选 |
| B4 | Mapillary | 未实测 | 绿视率等（需 CV，本轮不做） |

**状态**：`data/osm_attrs/` 已建成（见 `docs/data_alternatives_grab_crowdsensim.md` §8.4），
A′ 已不存在"拿不到 Grab 就做不了"的属性依赖。

---

## 四、L3 叫车语义：唯一真正缺位的一层

公开数据里**没有**与 Grab-Posisi 同构的"接单/渠道/拒单"字段。可选路径：

1. **Porto UCI 原版**（含 `CALL_TYPE`）——需解决限速问题（换网络/代理，或挂机慢下）；
2. **DiDi 申请制数据**——同样面临审批周期；
3. **诚实降级**：把"渠道差异"作为**敏感性分析**而非主结论，在论文局限中写明。

**建议**：不在 L3 上空等。把本文结论锚在 L1（真实轨迹）+ L2（可重建属性）上，
L3 相关分析一律标注为机制层（合成），这是审稿人最认可的处理方式。

---

## 五、当前推荐方案（已落地）

| 实验 | 数据来源 | 标注 |
|---|---|---|
| 主实验 | T-Drive（真实轨迹） | `tdrive(real)` |
| 跨数据集验证 | **GeoLife（真实稠密轨迹）+ Porto（真实出租车 OD）** | `geolife(real)` / `porto(real, OD-only, CC-BY-4.0)` |
| 城市属性 | OSM 实测土地利用（犯罪层仍合成） | `urban=osm` |
| 偏好 | 合成（无公开偏好调查） | `pref=archetype/revealed` |

### 论文"数据可得性声明"应写四句

1. Grab-Posisi 官方轨迹与属性表未公开发布，本轮邮件申请未获回复；
2. 本文以 **GeoLife + Porto** 两份真实公开数据替代其轨迹层，许可分别为 MS 学术使用 / CC BY 4.0；
3. 其道路与 POI 属性层按同构定义在 **OSM + Overture** 上重建，脚本可复现；
4. 叫车渠道语义无公开同构数据，相关分析仅作机制层报告，不作外部效度声明。

---

## 六、复现命令

```powershell
# Porto（CC BY 4.0，实测 26 s）
curl.exe -L -o "D:\composition\data\porto\porto_trajectories_all.csv" `
  "https://ndownloader.figshare.com/files/22677902"

# 校验 MD5（应为 a8c566a265bc3d1d59ff4140b44bce14）
py -3.14 -c "import hashlib;p=r'D:\composition\data\porto\porto_trajectories_all.csv';h=hashlib.md5();f=open(p,'rb');[h.update(b) for b in iter(lambda:f.read(1<<20),b'')];print(h.hexdigest())"
```
