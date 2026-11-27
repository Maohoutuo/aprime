# -*- coding: utf-8 -*-
"""重建提交用的 Word 稿并导出 PDF（一条命令完成两步）。

    py -3.14 A_prime_followup\\paper\\rebuild_submission.py

等价于先跑 build_docx.py 生成 submission.docx，再用 Word COM 导出 submission.pdf。
导出依赖本机安装了 Microsoft Word；未安装时只生成 docx 并给出提示，不静默失败。
"""

from __future__ import annotations

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DOCX = os.path.join(HERE, "submission.docx")
PDF = os.path.join(HERE, "submission.pdf")


def main() -> int:
    print("[1/2] 生成 docx ...")
    sys.argv = [os.path.join(HERE, "build_docx.py")]
    runpy.run_path(sys.argv[0], run_name="__main__")
    if not os.path.exists(DOCX):
        print("错误：未生成", DOCX)
        return 1
    print("[2/2] 导出 PDF ...")
    try:
        import win32com.client as win32
    except Exception as exc:  # noqa: BLE001
        print("跳过 PDF 导出：未安装 pywin32（%r）。docx 已生成。" % (exc,))
        return 0
    try:
        app = win32.Dispatch("Word.Application")
        app.Visible = False
        try:
            doc = app.Documents.Open(DOCX, ReadOnly=True)
            doc.ExportAsFixedFormat(PDF, 17)
            doc.Close(False)
        finally:
            app.Quit()
    except Exception as exc:  # noqa: BLE001
        print("导出 PDF 失败（可能未安装 Microsoft Word）：%r" % (exc,))
        print("docx 已生成，可手动另存为 PDF。")
        return 0
    print("完成：", DOCX)
    print("完成：", PDF, os.path.getsize(PDF), "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
