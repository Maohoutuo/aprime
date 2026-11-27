# -*- coding: utf-8 -*-
"""三模型全量对比驱动：scale × theta × model 扫描，并发 + 断点续跑 + 汇总。

    py -3.14 A_prime_followup\\experiments\\run_three_model_sweep.py

每个 (scale, theta, model) 组合独立跑 run_llm_candidates.py，输出到独立目录，
已存在的输出会跳过（断点续跑）。最后汇总成对比表，打印并写
results/llm_three_model_summary.{json,md}。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import mean

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENVFILE = r"D:\composition\agentsense\.env"
BASE = os.path.join(ROOT, "aprime", "results", "llm_three_model_nopad")
SUMMARY_STEM = os.path.join(BASE, "llm_three_model_nopad_summary")

MODELS = [
    "deepseek-ai/DeepSeek-V4-Flash",
    "deepseek-ai/DeepSeek-V3.2",
    "Qwen/Qwen3.8-27B",
]
SCALES = ["small", "medium"]
THETAS = ["0", "0.15", "0.3", "0.45", "0.6"]
SEEDS = "30"
NW = "20"
MAX_WORKERS = 6


def safe(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model)


def expected_path(scale: str, theta: str, model: str) -> str:
    outdir = os.path.join(BASE, f"{scale}_theta{theta}")
    fn = f"llm_candidates_tdrive_{scale}_n{SEEDS}_llm{safe(model)}_coverage.json"
    return os.path.join(outdir, fn)


def run_one(scale: str, theta: str, model: str) -> str:
    outdir = os.path.join(BASE, f"{scale}_theta{theta}")
    exp = expected_path(scale, theta, model)
    if os.path.exists(exp):
        return f"[skip] {scale} θ={theta} {model}"
    cmd = [
        "py", "-3.14", os.path.join("aprime", "experiments", "run_llm_candidates.py"),
        "--mode", "llm", "--provider", "siliconflow", "--model", model,
        "--env-file", ENVFILE, "--dataset", "tdrive", "--scale", scale,
        "--n-workers", NW, "--theta", theta, "--seeds", SEEDS, "--out-dir", outdir,
        "--min-cand", "5",
        # 只评模型自选：补齐会按满意度降序把 OPT 路线顺带塞进来，污染模型间比较
        "--no-pad",
    ]
    t0 = time.time()
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    dt = time.time() - t0
    if r.returncode != 0:
        return f"[FAIL] {scale} θ={theta} {model} ({dt:.0f}s): {r.stderr.strip()[-300:]}"
    return f"[ok] {scale} θ={theta} {model} ({dt:.0f}s)"


def summarize() -> dict:
    rows = []
    for scale in SCALES:
        for theta in THETAS:
            for model in MODELS:
                p = expected_path(scale, theta, model)
                if not os.path.exists(p):
                    continue
                with open(p, encoding="utf-8") as fh:
                    d = json.load(fh)
                llm_rows = [r for r in d.get("rows", [])
                            if r.get("exp") == "E4.2" and r.get("mode") == "llm"]
                if not llm_rows:
                    continue
                hr = mean(r["hit_rate"] for r in llm_rows if r.get("hit_rate") is not None)
                rt = mean(r["ratio"] for r in llm_rows)
                usg = d.get("llm", {}).get("stats", {})
                tok = int(usg.get("prompt_tokens", 0)) + int(usg.get("completion_tokens", 0)) \
                    + int(usg.get("prompt_tokens_cached", 0)) + int(usg.get("completion_tokens_cached", 0))
                rows.append({
                    "scale": scale, "theta": float(theta), "model": model,
                    "hit_rate": round(hr, 4), "ratio": round(rt, 4),
                    "tokens": tok,
                    "failure_rate": d.get("llm", {}).get("failure_rate"),
                    "n_parse_retries": d.get("llm", {}).get("n_parse_retries_total"),
                })
    # 按模型聚合（跨 scale/theta 平均）
    per_model = {}
    for m in MODELS:
        rs = [r for r in rows if r["model"] == m]
        if rs:
            per_model[m] = {
                "n_cells": len(rs),
                "hit_rate": round(mean(r["hit_rate"] for r in rs), 4),
                "ratio": round(mean(r["ratio"] for r in rs), 4),
                "tokens": sum(r["tokens"] for r in rs),
            }
    return {"rows": rows, "per_model": per_model}


def main() -> int:
    os.makedirs(BASE, exist_ok=True)
    tasks = [(s, t, m) for s in SCALES for t in THETAS for m in MODELS]
    print(f"总任务 {len(tasks)} 个，并发 {MAX_WORKERS}，开始……", flush=True)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_one, *t): t for t in tasks}
        done = 0
        for f in as_completed(futs):
            done += 1
            print(f"({done}/{len(tasks)}) {f.result()}", flush=True)

    summary = summarize()
    with open(SUMMARY_STEM + ".json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    def f3(v):
        return "—" if v is None else f"{v:.3f}"

    lines = [
        "# 三模型全量对比（scale × θ × model 扫描）", "",
        f"规模 {SCALES}，θ∈{THETAS}，每格 {SEEDS} 种子 × {NW} 参与者，"
        f"source=synthetic，min_cand=5，provider=siliconflow，no-pad（只计模型自选）。", "",
        "## 按模型聚合（跨所有 scale/θ 平均）", "",
        "| 模型 | 格数 | 平均 hit_rate | 平均近似比 | 总 token |",
        "|---|---:|---:|---:|---:|",
    ]
    for m, v in summary["per_model"].items():
        lines.append(f"| {m} | {v['n_cells']} | {f3(v['hit_rate'])} | "
                     f"{f3(v['ratio'])} | {v['tokens']:,} |")
    lines += ["", "## 逐格明细", "",
              "| scale | θ | 模型 | hit_rate | 近似比 | token | 失败率 | 解析重试 |",
              "|---|---:|---|---:|---:|---:|---:|---:|"]
    for r in sorted(summary["rows"], key=lambda x: (x["scale"], x["theta"], x["model"])):
        lines.append(f"| {r['scale']} | {r['theta']:.2f} | {r['model']} | "
                     f"{f3(r['hit_rate'])} | {f3(r['ratio'])} | {r['tokens']:,} | "
                     f"{f3(r['failure_rate'])} | {r['n_parse_retries']} |")
    with open(SUMMARY_STEM + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print("\n===== 按模型聚合 =====")
    for m, v in summary["per_model"].items():
        print(f"{m:32s} hit={f3(v['hit_rate'])} ratio={f3(v['ratio'])} tokens={v['tokens']:,}")
    print(f"\nwrote {SUMMARY_STEM}.json")
    print(f"wrote {SUMMARY_STEM}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
