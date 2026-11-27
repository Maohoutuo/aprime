# -*- coding: utf-8 -*-
"""从 results/real_scale_feasibility{,/_geolife}.json 读取完整 summary，生成
LaTeX 附录表 paper/latex/appendix.tex。

    py -3.14 paper/build_appendix.py
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results")
OUT = os.path.join(HERE, "latex", "appendix.tex")

DATASETS = [
    ("T-Drive", os.path.join(RESULTS, "real_scale_feasibility.json")),
    ("GeoLife", os.path.join(RESULTS, "real_scale_feasibility_geolife.json")),
]

HEAD = (
    "\\section{附录 A：大规模可行性诊断完整结果}\n"
    "\\label{app:scale}\n"
    "本附录给出 §3.6 大规模诊断（P5）在 T-Drive 与 GeoLife 两个真实数据源上的完整\n"
    "$4$ 规模 $\\times$ $4$ 预算档位网格（每格 $6$ 个实例：$2$ 实例 $\\times$ $3$ 个 $\\theta$）。\n"
    "预算档位为相对满足 $\\kappa=1$ 下界最低成本的比例。\n\n"
)


def _table(name: str, summary: list) -> str:
    cols = 12
    lines = [
        "\\begin{center}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{longtable}{r r r r r r r r r r r r}",
        "\\caption{%s：大规模可行性诊断完整结果}\\label{tab:scale-%s}\\\\"
        % (name, name.lower().replace("-", "")),
        "\\toprule",
        "参与者 & 档位 & 格数 & 可行率 & 平均合法人 & $\\kappa_{\\mathrm{eff}}$ 均值"
        " & $\\kappa_{\\mathrm{eff}}$ 范围 & GQC floor\\_ok & GQC $\\kappa_{\\mathrm{eff}}$"
        " & MILP & 诊断均值(s) & 诊断最大(s) \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "参与者 & 档位 & 格数 & 可行率 & 平均合法人 & $\\kappa_{\\mathrm{eff}}$ 均值"
        " & $\\kappa_{\\mathrm{eff}}$ 范围 & GQC floor\\_ok & GQC $\\kappa_{\\mathrm{eff}}$"
        " & MILP & 诊断均值(s) & 诊断最大(s) \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]
    for s in summary:
        lines.append(
            "%d & %.1f & %d & %.2f & %.1f & %.3f & [%.3f, %.3f] & %.2f & %.3f & %d & %.4f & %.4f \\\\"
            % (s["n_workers"], s["tier"], s["n"], s["feasible_rate"], s["mean_eligible"],
               s["kappa_eff_mean"], s["kappa_eff_min"], s["kappa_eff_max"],
               s["gqc_floor_ok_rate"], s["gqc_kappa_eff_mean"], s["backend_ilp"],
               s["mean_diag_time"], s["max_diag_time"])
        )
    lines += ["\\end{longtable}", "\\end{center}", "", ""]
    assert cols == 12
    return "\n".join(lines)


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    chunks = [HEAD]
    for name, path in DATASETS:
        with open(path, "r", encoding="utf-8") as fh:
            summary = json.load(fh)["summary"]
        chunks.append(_table(name, summary))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(chunks))
    print("wrote", OUT)


if __name__ == "__main__":
    main()