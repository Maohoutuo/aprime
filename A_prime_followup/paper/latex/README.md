# 论文提交稿（LaTeX）

`main.tex` 为总入口，`\input` 三个分节文件：`sec_intro.tex`、`sec_feasibility.tex`、`sec_experiments.tex`。

## 编译

需安装 TeX Live 或 MiKTeX（含 `ctex` 宏包）。用 **xelatex** 编译（ctex 中文需要 XeTeX）：

```powershell
cd A_prime_followup\paper\latex
xelatex main.tex
xelatex main.tex   # 第二遍解析交叉引用与图号
```

产物为 `main.pdf`。

## 依赖

- 文档类：`ctexart`（TeX Live/MiKTeX 自带；Windows 默认 SimSun/SimHei，无需额外配置）
- 宏包：`geometry, amsmath, amssymb, amsthm, booktabs, longtable, array, tabularx, graphicx, caption, hyperref`
- 图：`../results/pareto_quota_tdrive.png`（相对 `latex/` 目录）

## 转 Word（可选）

若本机有 pandoc，可由 Markdown 草稿直接生成 docx：

```powershell
pandoc A_prime_followup\paper\section4_feasibility.md A_prime_followup\paper\section5_experiments.md `
  -o A_prime_followup\paper\submission.md.docx
```

但本仓库已用 `python-docx` 生成排版更完整的 `paper/submission.docx`（脚本：`paper/build_docx.py`），包含标题、摘要、三节正文、全部表格与 Pareto 主图，可直接作为 Word 提交稿。

## 附录

`appendix.tex`（附录 A：大规模可行性诊断完整结果，含 T-Drive 与 GeoLife 两张完整表）由脚本从 `results/*.json` 生成，不要手工编辑：

```powershell
py -3.14 A_prime_followup\paper\build_appendix.py
```

`main.tex` 末尾已 `\appendix` 后 `\input{appendix}`。
