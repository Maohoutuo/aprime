# 公平结论的稳健性：分组口径 × 群体比例 × 异质度（source=`tdrive`）

实例 8，θ∈[0.0, 0.3]，φ∈[0.0, 0.95]，scheme∈['value', 'quantile', 'quantile_tied', 'adaptive']，分位切点 [[0.2, 0.8], [0.3, 0.7], [0.4, 0.6]]（仅 quantile 系），预算倍率 1.2，候选 k=12。

## 核心主张的成立比例

主张：**capability_share 的 exclusion_gap > person_share 的 exclusion_gap**
（即「按能力份额分名额会把低能力组结构性挤出」）。

* 全部 **256** 格中成立 **0.746**；
* exclusion_gap：person_share 0.092 vs capability_share 0.290；
* 覆盖：person_share 42.918 vs capability_share 36.562；
* gqc_gap：person_share 0.062 vs capability_share 0.134。

## 按分组口径 × 群体比例

| scheme | edges | 格数 | 主张成立率 | exclusion_gap(person) | exclusion_gap(capability) | 覆盖(person) | 覆盖(capability) |
|---|---|---:|---:|---:|---:|---:|---:|
| value | — | 32 | 0.781 | 0.100 | 0.290 | 42.812 | 39.281 |
| quantile | 0.2–0.8 | 32 | 0.531 | 0.098 | 0.172 | 42.719 | 35.250 |
| quantile | 0.3–0.7 | 32 | 0.562 | 0.116 | 0.224 | 43.000 | 33.844 |
| quantile | 0.4–0.6 | 32 | 0.781 | 0.069 | 0.336 | 42.844 | 35.125 |
| quantile_tied | 0.2–0.8 | 32 | 0.750 | 0.094 | 0.281 | 42.969 | 34.281 |
| quantile_tied | 0.3–0.7 | 32 | 0.875 | 0.075 | 0.342 | 42.906 | 37.031 |
| quantile_tied | 0.4–0.6 | 32 | 0.906 | 0.086 | 0.380 | 43.281 | 38.406 |
| adaptive | — | 32 | 0.781 | 0.100 | 0.290 | 42.812 | 39.281 |

## 按能力异质度 φ

| φ | 格数 | 主张成立率 | exclusion_gap(person) | exclusion_gap(capability) |
|---:|---:|---:|---:|---:|
| 0.0 | 128 | 0.617 | 0.095 | 0.222 |
| 0.95 | 128 | 0.875 | 0.089 | 0.357 |

## 按阈值 θ

| θ | 格数 | 主张成立率 | exclusion_gap(person) | exclusion_gap(capability) |
|---:|---:|---:|---:|---:|
| 0.0 | 128 | 0.820 | 0.079 | 0.318 |
| 0.3 | 128 | 0.672 | 0.105 | 0.261 |

## 读法

* **成立率 <1.0 就是要如实报告的边界**：若某些分组口径下主张不成立，说明「能力份额挤出低能力组」不是普适规律，而是依赖分档方式；论文必须给出条件而不是无条件的规范建议；
* `value`/`adaptive` 的 edges 记为「—」，因为它们按能力值而非名次分档，改分位点无效——把它们与 quantile 系并列比较时须注意这一点；
* 每组格数不均为正常（quantile 系有 3 种比例、value/adaptive 只有 1 种）。

真实轨迹来源 `tdrive`；城市属性 `osm`；偏好恒合成。
