# -*- coding: utf-8 -*-
"""Build the Word document from _docx_content.CONTENT (UTF-8 Chinese data)."""
import os
import sys

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _docx_content import CONTENT  # noqa: E402

OUT = os.path.join(HERE, "\u7814\u7a76\u5185\u5bb9\u4e0e\u521b\u65b0\u70b9.docx")
FONT = "\u5fae\u8f6f\u96c5\u9ed1"  # Chinese font name via escapes


def set_font(run, size=10.5, bold=False, color=None):
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_title(doc, text, size=18):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run(text), size, bold=True)


def add_subtitle(doc, text, size=11):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run(text), size, color=RGBColor(0x60, 0x60, 0x60))


def add_h1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    set_font(p.add_run(text), 13, bold=True,
             color=RGBColor(0x1F, 0x3A, 0x5F))


def add_h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    set_font(p.add_run(text), 11.5, bold=True,
             color=RGBColor(0x2E, 0x55, 0x88))


def add_para(doc, text, indent=True):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(4)
    if indent:
        p.paragraph_format.first_line_indent = Pt(21)
    set_font(p.add_run(text), 10.5)


def add_bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(3)
    set_font(p.add_run(text), 10.5)


def add_table(doc, grid):
    headers, rows = grid[0], grid[1:]
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        set_font(cell.paragraphs[0].add_run(str(h)), 9.5, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            set_font(cells[i].paragraphs[0].add_run(str(value)), 9)
    for row in table.rows:
        row.cells[0].width = Inches(1.6)
        row.cells[1].width = Inches(2.6)
        row.cells[2].width = Inches(2.6)


def main():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.9)
    section.bottom_margin = Inches(0.9)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)

    handlers = {
        "title": lambda t: add_title(doc, t),
        "subtitle": lambda t: add_subtitle(doc, t),
        "h1": lambda t: add_h1(doc, t),
        "h2": lambda t: add_h2(doc, t),
        "para": lambda t: add_para(doc, t),
        "bullet": lambda t: add_bullet(doc, t),
        "table": lambda t: add_table(doc, t),
    }
    for kind, text in CONTENT:
        handlers[kind](text)

    doc.save(OUT)
    print("wrote", OUT, "items", len(CONTENT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
