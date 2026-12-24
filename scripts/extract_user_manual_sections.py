#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build local data/aifly_user_manual_sections.json from a user-supplied Orange Pi AIFLY PDF.

This repository does not redistribute the copyrighted Orange Pi AIFLY User Manual text.
Download the official PDF from Orange Pi and run this script locally to produce the
gitignored `data/aifly_user_manual_sections.json` consumed by `eval/aifly_15_tools.py`,
`eval/eval_dualcore_v2.py`, and `scripts/build_sft_v2.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,3})\.?\s+(.{2,100})$")


def extract_pages(pdf_path: Path) -> list[str]:
    try:
        from pypdf import PdfReader  # type: ignore
        return [(p.extract_text() or "") for p in PdfReader(str(pdf_path)).pages]
    except ImportError:
        pass
    try:
        import fitz  # type: ignore
        with fitz.open(str(pdf_path)) as doc:
            return [page.get_text("text") for page in doc]
    except ImportError:
        pass
    if shutil.which("pdftotext"):
        raw = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True)
        return raw.split("\f")
    raise SystemExit("Install pypdf (`pip install pypdf`), pymupdf, or poppler `pdftotext` first.")


def build_sections(pages: list[str]) -> list[dict]:
    sections: list[dict] = []
    cur: dict | None = None
    buf: list[str] = []

    def flush(end_page: int) -> None:
        nonlocal cur, buf
        if cur is None:
            return
        text = "\n".join(buf).strip()
        cur["end_page"] = end_page
        cur["subtree_end_page"] = end_page
        cur["char_count"] = len(text)
        cur["text"] = text
        cur["keywords"] = sorted({w.lower() for w in re.findall(r"[A-Za-z0-9_.-]{3,}", cur["title"])})
        sections.append(cur)
        cur, buf = None, []

    for pno, page_txt in enumerate(pages, 1):
        for ln in page_txt.splitlines():
            s = ln.strip()
            m = HEADING_RE.match(s)
            if m and len(s) < 90:
                flush(pno)
                sec_id, title = m.group(1), s
                cur = {
                    "id": sec_id,
                    "level": sec_id.count(".") + 1,
                    "title": title,
                    "start_page": pno,
                }
                buf = [s]
            elif cur is not None:
                buf.append(ln)
    flush(len(pages))
    return sections


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract local manual index JSON from user-supplied PDF.")
    ap.add_argument("--pdf", type=Path, required=True, help="Path to official Orange Pi AIFLY User Manual PDF")
    ap.add_argument("--pinout", type=Path, default=ROOT / "data/aifly_pinout_40pin.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/aifly_user_manual_sections.json")
    args = ap.parse_args()
    if not args.pdf.is_file():
        print(f"[ERROR] PDF not found: {args.pdf}", file=sys.stderr)
        return 1
    pages = extract_pages(args.pdf)
    pinout = json.loads(args.pinout.read_text(encoding="utf-8")).get("pinout_40pin", []) if args.pinout.is_file() else []
    sections = build_sections(pages)
    payload = {
        "source_pdf": args.pdf.name,
        "sha256": hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
        "title": "Orange Pi AIFLY (Hi3403) User Manual (Locally Extracted)",
        "total_pages": len(pages),
        "total_chars": sum(len(p) for p in pages),
        "total_sections": len(sections),
        "pinout_40pin": pinout,
        "sections": sections,
        "pages": [{"page": i + 1, "text": t} for i, t in enumerate(pages)],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {args.out} ({len(pages)} pages, {len(sections)} sections, {len(pinout)} pins)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
