# -*- coding: utf-8 -*-
"""Convert a simple markdown file into a formatted Word document (DOCX).

Supports headings, paragraphs, blockquotes, unordered/ordered lists, pipe
tables, fenced code blocks, inline bold/italic/code, and a page-number footer.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HEADINGS = ["Title", "Heading 1", "Heading 2", "Heading 3"]

_MATH_DISPLAY = re.compile(r"\\\[(.*?)\\\]", re.S)
_MATH_INLINE = re.compile(r"\\\((.*?)\\\)", re.S)


def _convert_math(text: str) -> str:
    """Turn LaTeX-style display/inline math into readable Unicode text."""
    text = _MATH_DISPLAY.sub(lambda m: _latex_to_text(m.group(1)), text)
    return _MATH_INLINE.sub(lambda m: _latex_to_text(m.group(1)), text)


def _latex_to_text(raw: str) -> str:
    symbols = {
        r"\leq": "≤", r"\geq": "≥", r"\sum": "Σ", r"\forall": "∀",
        r"\in": "∈", r"\le": "≤", r"\ge": "≥", r"\cdot": "·",
        r"\quad": " ", r"\alpha": "α", r"\beta": "β", r"\theta": "θ",
        r"\lambda": "λ", r"\max": "max", r"\min": "min", r"\text": "",
        r"\mathcal": "", r"\, ": " ", r"\,": " ",
    }
    text = raw.strip()
    text = re.sub(r"\\(?:text|mathrm|mathbf|mathcal)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", text)
    for key in sorted(symbols, key=len, reverse=True):
        text = text.replace(key, symbols[key])
    text = re.sub(r"\\{}", "", text)
    text = re.sub(r"[_^]\{([^{}]*)\}", r"\1", text)
    return re.sub(r"\\[a-zA-Z]*", " ", text).replace("{", "").replace("}", "")


def _set_east_asian(run, name="Microsoft YaHei"):
    rfonts = run._element.get_or_add_rPr().get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), name)


def _shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _configure_styles(doc):
    for name in ["Normal", *HEADINGS]:
        style = doc.styles[name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.styles["Normal"].paragraph_format.space_after = Pt(5)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.18
    doc.styles["Title"].font.size = Pt(22)
    doc.styles["Title"].font.bold = True
    doc.styles["Title"].font.color.rgb = RGBColor(31, 78, 121)
    doc.styles["Heading 1"].font.color.rgb = RGBColor(31, 78, 121)
    doc.styles["Heading 1"].font.size = Pt(16)
    doc.styles["Heading 2"].font.color.rgb = RGBColor(46, 116, 181)
    doc.styles["Heading 2"].font.size = Pt(13)
    doc.styles["Heading 3"].font.size = Pt(11.5)


def _add_rich_text(paragraph, text):
    text = _convert_math(text)
    parts = re.split(r"(\*\*.*?\*\*|`[^`]+`|\*[^*]+\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        elif part.startswith("*") and part.endswith("*"):
            run = paragraph.add_run(part[1:-1])
            run.italic = True
        else:
            paragraph.add_run(part)
    for run in paragraph.runs:
        run.font.name = run.font.name or "Microsoft YaHei"
        _set_east_asian(run)


def _add_table(doc, block):
    rows = [[c.strip() for c in row.strip().strip("|").split("|")] for row in block]
    if len(rows) > 1 and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in rows[1]):
        rows.pop(1)
    ncols = max(len(r) for r in rows)
    table = doc.add_table(rows=1, cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for ridx, row in enumerate(rows):
        cells = table.rows[0].cells if ridx == 0 else table.add_row().cells
        for cidx in range(ncols):
            cell = cells[cidx]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            value = row[cidx] if cidx < len(row) else ""
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            _add_rich_text(p, value)
            for run in p.runs:
                run.font.size = Pt(8.5)
                if ridx == 0:
                    run.bold = True
            if ridx == 0:
                _shade(cell, "D9EAF7")
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def convert(md_path: str, out_path: str) -> Path:
    lines = Path(md_path).read_text(encoding="utf-8").splitlines()
    doc = Document()
    _configure_styles(doc)
    sec = doc.sections[0]
    sec.top_margin = Inches(0.72)
    sec.bottom_margin = Inches(0.72)
    sec.left_margin = Inches(0.82)
    sec.right_margin = Inches(0.82)

    def para(text, style=None):
        p = doc.add_paragraph(style=style)
        _add_rich_text(p, text)
        return p

    i, n, first = 0, len(lines), True
    while i < n:
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if s.startswith("|"):
            block = []
            while i < n and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            _add_table(doc, block)
            continue
        if s.startswith("```"):
            code = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.2)
            p.paragraph_format.space_after = Pt(7)
            run = p.add_run("\n".join(code))
            run.font.name = "Consolas"
            run.font.size = Pt(9)
            i += 1
            continue
        m = re.match(r"^(#{1,3})\s+(.*)$", s)
        if m:
            level = len(m.group(1))
            if level == 1 and first:
                p = doc.add_paragraph(style="Title")
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _add_rich_text(p, m.group(2))
                first = False
            else:
                para(m.group(2), f"Heading {level}")
            i += 1
            continue
        if s.startswith(">"):
            p = para(s[1:].strip())
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.right_indent = Inches(0.2)
            for run in p.runs:
                run.italic = True
                run.font.color.rgb = RGBColor(75, 85, 99)
            i += 1
            continue
        m = re.match(r"^[-*]\s+(.*)$", s)
        if m:
            para(m.group(1), "List Bullet")
            i += 1
            continue
        m = re.match(r"^\d+\.\s+(.*)$", s)
        if m:
            para(m.group(1), "List Number")
            i += 1
            continue
        buf = [s]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith("#") or nxt.startswith("|") or nxt.startswith(">")
                    or nxt.startswith("```") or re.match(r"^[-*]\s+", nxt)
                    or re.match(r"^\d+\.\s+", nxt)):
                break
            buf.append(nxt)
            i += 1
        para(" ".join(buf))

    for section in doc.sections:
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer.add_run("研究方案与研究预算  ·  ")
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        footer._p.append(fld)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: build_docx.py <input.md> <output.docx>")
        sys.exit(2)
    print(convert(sys.argv[1], sys.argv[2]))
