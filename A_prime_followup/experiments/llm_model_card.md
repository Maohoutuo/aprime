# Model Card：LLM 候选生成器（E4.2 / E4.3）

## 基本信息

| 字段 | 值 |
|---|---|
| Provider | SiliconFlow（硅基流动） |
| 模型 | `deepseek-ai/DeepSeek-V4-Flash` |
| Base URL | `https://api.siliconflow.cn/v1` |
| API Key 环境变量 | `SILICONFLOW_API_KEY` |
| Prompt 风格 | `coverage`（覆盖最大化优先，与命中率指标一致） |
| Manifest | `A_prime_followup/experiments/llm_manifest_siliconflow.json` |

## 生成参数（冻结）

| 参数 | 值 | 说明 |
|---|---|---|
| temperature | 0.0 | 决策确定性，不抽样 |
| max_tokens | 256 | 避免推理 token 爆炸 |
| thinking | false | 已关闭；开启后 token 成本涨 100 倍以上 |
| cache | 启用 | 命中同一 (model, prompt_version, wid, 菜单签名) 时不重复调用 |

## 口径声明（论文中必须写明）

* `--mode llm`：真实调用 LLM 在每位参与者的编号菜单上做选择（见 `aprime/llm_gen.py`）。命中率与近似比均为实测。
* `--mode sim`（默认）：**未调用任何 LLM**。定理 3 的数学对象是「候选池 `C_u` 是否包含最优路线」与「污染比例 η」，与生成器是 LLM、启发式还是随机采样无关。本模式验证的是定理 3 的界结构（一致性 $(1-\varepsilon)$·OPT 与鲁棒性 $(1-\varepsilon)(1-\eta')$），不是某个具体 LLM 的质量。
* `--mode llm` 下不跑 E4.3（污染实验），因为污染需要可控基线。

## 冒烟测试参考（真实调用，已跑通）

| 项目 | 数值 |
|---|---|
| 实发请求 | 20 次 |
| 失败 | 0 次 |
| 补齐 | 0 次 |
| prompt + completion token | 7,521 |
| 墙上时间 | 34.6 s |
| 命中率 | 0.833 |
| 近似比 A′/OPT | 0.950 |
| 参考成本 | ≈3–5 元（单模型，tdrive_small） |

## 复现命令

双击 `A_prime_followup/experiments/llm_repro.bat`，或在命令行：

```powershell
py -3.14 aprime\experiments\run_llm_candidates.py --mode llm --provider siliconflow --env-file D:\composition\agentsense\.env --dataset tdrive --scale small --n-workers 20 --theta 0.3 --seeds 1 --out-dir aprime\results\llm_smoke
```

预期输出：`wrote ...json` 与 `wrote ...md`，末尾打印 `LLM 用量 ... 失败 0 次`。

## 正式实验预算建议

| 场景 | 预估成本 | 备注 |
|---|---|---|
| 单模型全套（小/中规模 × 3 θ × 3 种子） | 约 3–5 元 | 可直接按 manifest 跑完 |
| 三模型对比全套 | 约 10–15 元 | DeepSeek-V4-Flash + V3.2 + Qwen3.8-27B |
| 加污染实验 | 不在 llm 模式下跑 | E4.3 污染用 sim 模式，不烧 token |

建议单次正式实验预算上限：50 元。不开启 `--thinking`。

## 安全

* `.env` 不提交；本 repo 只留 `.env.example`（纯占位符，不含真实 key）。
* 旧账号 key（18 元）与新账号 key（80 元）若并存，分别用 `SILICONFLOW_API_KEY`、`SILICONFLOW_API_KEY_2`；程序默认读 `SILICONFLOW_API_KEY`。
