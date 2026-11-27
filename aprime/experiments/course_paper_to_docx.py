# -*- coding: utf-8 -*-
r"""把 course_paper.md（计算机学报体例标记稿）排成可直接送审的 .docx。

体例来源：CJC-Templet_Word2003.doc 实测规格
  A4(210x297mm)，页边距 左右 20mm、上下 26mm
  题目 22pt 黑体居中；作者 16pt 仿宋居中；单位 7.5pt 宋体居中
  摘要/关键词正文 9pt；正文 9pt；一级标题 12pt 黑体；二级标题 10.5pt 黑体
  表题/图题 8.5pt 居中；参考文献 7.5pt

正文标记：
  [TITLE_ZH] [AUTHOR_ZH] [AFFIL_ZH] [EMAIL_ZH]
  [ABSTRACT_ZH] [KEYWORDS_ZH] [TITLE_EN] [AUTHOR_EN] [AFFIL_EN]
  [EMAIL_EN] [ABSTRACT_EN] [KEYWORDS_EN] [AUTHOR_NOTE] [BIO]
  [EQ n]<latex>   [TABLECAP] 表n 题名   [FIG path|图题]   [PAGEBREAK]

用法：
    py experiments/course_paper_to_docx.py
    py experiments/course_paper_to_docx.py --src course_paper.md --out course_paper.docx
"""

from __future__ import annotations

import argparse
import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from md_to_docx import latex_to_omml  # noqa: E402

HEI = "黑体"
FANGSONG = "仿宋_GB2312"
SONG = "宋体"
TNR = "Times New Roman"

BODY_PT = 9.0
SMALL_PT = 7.5
CAP_PT = 8.5

STATS = {"eq": 0, "eq_fallback": 0, "tables": 0, "images": 0,
         "headings": 0, "paras": 0, "meta": 0}


# ---------------------------------------------------------------- 字体工具
def set_run_font(run, west: str, east: str, size: float,
                 bold: bool = False, italic: bool = False) -> None:
    run.font.name = west
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = rPr.makeelement(qn("w:rFonts"), {})
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), east)


BOLD = re.compile(r"\*\*(.+?)\*\*")


def add_text(par, text: str, west: str = TNR, east: str = SONG,
             size: float = BODY_PT, bold: bool = False) -> None:
    """写入一段文本，识别 **粗体**。"""
    pos = 0
    for m in BOLD.finditer(text):
        if m.start() > pos:
            set_run_font(par.add_run(text[pos:m.start()]), west, east, size, bold)
        set_run_font(par.add_run(m.group(1)), west, east, size, True)
        pos = m.end()
    if pos < len(text):
        set_run_font(par.add_run(text[pos:]), west, east, size, bold)


def new_par(doc, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before: float = 0,
            after: float = 0, first_indent_pt: float = 0):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.0
    if first_indent_pt:
        pf.first_line_indent = Pt(first_indent_pt)
    return p


# ---------------------------------------------------------------- 公式
EQ = re.compile(r"^\[EQ\s*(\d+)\]\s*(.+)$")


def add_equation(doc, num: str, latex: str) -> None:
    """公式居中，编号右对齐（用制表位实现）。"""
    p = new_par(doc, WD_ALIGN_PARAGRAPH.CENTER, before=3, after=3)
    omml = latex_to_omml(latex.strip())
    if omml is not None:
        p.add_run()._r.append(omml)
        STATS["eq"] += 1
    else:
        set_run_font(p.add_run(latex.strip()), TNR, SONG, BODY_PT)
        STATS["eq_fallback"] += 1
    # 编号：同一行内右对齐
    from docx.enum.text import WD_TAB_ALIGNMENT
    pf = p.paragraph_format
    pf.tab_stops.add_tab_stop(Mm(170), WD_TAB_ALIGNMENT.RIGHT)
    set_run_font(p.add_run("\t(" + num + ")"), TNR, SONG, BODY_PT)


# ---------------------------------------------------------------- 表格
def split_row(line: str):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def is_sep(cells) -> bool:
    return all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c)


def add_table(doc, lines) -> None:
    rows = [split_row(ln) for ln in lines]
    if len(rows) >= 2 and is_sep(rows[1]):
        header, body = rows[0], rows[2:]
    else:
        header, body = None, rows
    ncols = max(len(r) for r in rows)
    table = doc.add_table(rows=(1 if header else 0) + len(body), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    def fill(cells, vals, bold=False):
        for k in range(ncols):
            cell = cells[k]
            cell.text = ""
            par = cell.paragraphs[0]
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.space_before = Pt(1)
            par.paragraph_format.space_after = Pt(1)
            par.paragraph_format.line_spacing = 1.0
            txt = vals[k] if k < len(vals) else ""
            add_text(par, txt, TNR, SONG, SMALL_PT, bold)

    start = 0
    if header:
        fill(table.rows[0].cells, header, bold=True)
        start = 1
    for j, r in enumerate(body):
        fill(table.rows[start + j].cells, r)
    STATS["tables"] += 1


# ---------------------------------------------------------------- 图片
FIG = re.compile(r"^\[FIG\s+([^|\]]+)\|(.+)\]$")


def add_figure(doc, rel: str, caption: str) -> None:
    path = rel.strip()
    if not os.path.isabs(path):
        path = os.path.join(ROOT, path)
    path = os.path.normpath(path)
    if os.path.exists(path):
        doc.add_picture(path, width=Mm(150))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        STATS["images"] += 1
    else:
        p = new_par(doc, WD_ALIGN_PARAGRAPH.CENTER)
        set_run_font(p.add_run(f"[缺图: {rel}]"), TNR, SONG, BODY_PT)
    cap = new_par(doc, WD_ALIGN_PARAGRAPH.CENTER, before=3, after=6)
    add_text(cap, caption, TNR, SONG, CAP_PT)


# ---------------------------------------------------------------- 元信息块
META = re.compile(r"^\[([A-Z_]+)\]\s*(.*)$")


def meta_style(key: str):
    """返回 (西文字体, 中文字体, 字号, 是否粗体, 对齐, 段前, 段后)。"""
    C = WD_ALIGN_PARAGRAPH.CENTER
    J = WD_ALIGN_PARAGRAPH.JUSTIFY
    return {
        "TITLE_ZH": (TNR, HEI, 22.0, False, C, 0, 6),
        "AUTHOR_ZH": (TNR, FANGSONG, 16.0, False, C, 0, 4),
        "AFFIL_ZH": (TNR, SONG, SMALL_PT, False, C, 0, 2),
        "EMAIL_ZH": (TNR, SONG, SMALL_PT, False, C, 0, 8),
        "ABSTRACT_ZH": (TNR, SONG, BODY_PT, False, J, 0, 3),
        "KEYWORDS_ZH": (TNR, SONG, BODY_PT, False, J, 0, 10),
        "TITLE_EN": (TNR, TNR, 14.0, True, C, 6, 4),
        "AUTHOR_EN": (TNR, TNR, 12.0, False, C, 0, 3),
        "AFFIL_EN": (TNR, TNR, SMALL_PT, False, C, 0, 2),
        "EMAIL_EN": (TNR, TNR, SMALL_PT, False, C, 0, 8),
        "ABSTRACT_EN": (TNR, TNR, BODY_PT, False, J, 0, 3),
        "KEYWORDS_EN": (TNR, TNR, BODY_PT, False, J, 0, 10),
        "AUTHOR_NOTE": (TNR, SONG, SMALL_PT, False, J, 0, 10),
    }[key]


def add_meta(doc, key: str, value: str) -> None:
    west, east, size, bold, align, before, after = meta_style(key)
    p = new_par(doc, align, before=before, after=after)
    if key in ("ABSTRACT_ZH", "KEYWORDS_ZH"):
        label = "摘要：" if key == "ABSTRACT_ZH" else "关键词："
        set_run_font(p.add_run(label), TNR, HEI, size, True)
        add_text(p, value, TNR, east, size)
    elif key in ("ABSTRACT_EN", "KEYWORDS_EN"):
        label = "Abstract: " if key == "ABSTRACT_EN" else "Key words: "
        set_run_font(p.add_run(label), TNR, TNR, size, True)
        add_text(p, value, TNR, TNR, size)
    elif key == "AUTHOR_NOTE":
        set_run_font(p.add_run("作者简介："), TNR, HEI, size, True)
        add_text(p, value, TNR, SONG, size)
    else:
        add_text(p, value, west, east, size, bold)
    STATS["meta"] += 1


# ---------------------------------------------------------------- 主流程
def convert(src: str, out: str) -> None:
    text = open(src, encoding="utf-8").read()
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = TNR
    normal.font.size = Pt(BODY_PT)
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = rPr.makeelement(qn("w:rFonts"), {})
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), SONG)

    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.left_margin = sec.right_margin = Mm(20)
    sec.top_margin = sec.bottom_margin = Mm(26)

    lines = text.split("\n")
    n = len(lines)
    i = 0

    def at_table(k: int) -> bool:
        return k < n and lines[k].strip().startswith("|")

    while i < n:
        raw = lines[i]
        s = raw.strip()
        if not s:
            i += 1
            continue

        if s == "[PAGEBREAK]":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            i += 1
            continue

        mi = META.match(s)
        if mi and mi.group(1) in {
            "TITLE_ZH", "AUTHOR_ZH", "AFFIL_ZH", "EMAIL_ZH", "ABSTRACT_ZH",
            "KEYWORDS_ZH", "TITLE_EN", "AUTHOR_EN", "AFFIL_EN", "EMAIL_EN",
            "ABSTRACT_EN", "KEYWORDS_EN", "AUTHOR_NOTE", "BIO",
        }:
            key, val = mi.group(1), mi.group(2)
            if key == "BIO":
                i += 1
                continue
            add_meta(doc, key, val)
            i += 1
            continue

        if s.startswith("[TABLECAP]"):
            cap = new_par(doc, WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3)
            add_text(cap, s[len("[TABLECAP]"):].strip(), TNR, HEI, CAP_PT, True)
            i += 1
            if at_table(i):
                buf = []
                while at_table(i):
                    buf.append(lines[i])
                    i += 1
                add_table(doc, buf)
                new_par(doc, after=4)
            continue

        fi = FIG.match(s)
        if fi:
            add_figure(doc, fi.group(1), fi.group(2))
            i += 1
            continue

        ei = EQ.match(s)
        if ei:
            add_equation(doc, ei.group(1), ei.group(2))
            i += 1
            continue

        if at_table(i):
            buf = []
            while at_table(i):
                buf.append(lines[i])
                i += 1
            add_table(doc, buf)
            new_par(doc, after=4)
            continue

        hm = re.match(r"^(#{1,6})\s+(.*)$", s)
        if hm:
            lvl = len(hm.group(1))
            if lvl == 1:
                p = new_par(doc, WD_ALIGN_PARAGRAPH.LEFT, before=10, after=4)
                add_text(p, hm.group(2), TNR, HEI, 12.0, True)
            else:
                p = new_par(doc, WD_ALIGN_PARAGRAPH.LEFT, before=7, after=3)
                add_text(p, hm.group(2), TNR, HEI, 10.5, True)
            STATS["headings"] += 1
            i += 1
            continue

        bm = re.match(r"^(\d+)\.\s+(.*)$", s)
        if bm:
            p = new_par(doc, WD_ALIGN_PARAGRAPH.JUSTIFY, before=2, after=2)
            p.paragraph_format.left_indent = Pt(12)
            p.paragraph_format.first_line_indent = Pt(-12)
            add_text(p, f"{bm.group(1)}. {bm.group(2)}", TNR, SONG, BODY_PT)
            STATS["paras"] += 1
            i += 1
            continue

        bm2 = re.match(r"^[-*]\s+(.*)$", s)
        if bm2:
            p = new_par(doc, WD_ALIGN_PARAGRAPH.JUSTIFY, before=2, after=2)
            p.paragraph_format.left_indent = Pt(12)
            p.paragraph_format.first_line_indent = Pt(-8)
            add_text(p, "· " + bm2.group(1), TNR, SONG, BODY_PT)
            STATS["paras"] += 1
            i += 1
            continue

        # 参考文献：以 [n] 开头的行，7.5pt
        if re.match(r"^\[\d+\]", s):
            p = new_par(doc, WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=1)
            p.paragraph_format.left_indent = Pt(16)
            p.paragraph_format.first_line_indent = Pt(-16)
            add_text(p, s, TNR, SONG, SMALL_PT)
            STATS["paras"] += 1
            i += 1
            continue

        p = new_par(doc, WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=3,
                    first_indent_pt=18)
        add_text(p, s, TNR, SONG, BODY_PT)
        STATS["paras"] += 1
        i += 1

    doc.save(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "course_paper.md"))
    ap.add_argument("--out", default=os.path.join(ROOT, "course_paper.docx"))
    args = ap.parse_args()
    convert(args.src, args.out)
    print(f"wrote {args.out}")
    print("统计:", STATS)


if __name__ == "__main__":
    main()
