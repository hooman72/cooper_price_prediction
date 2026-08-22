"""
build_report_pdfs.py
====================
Convert the two project Markdown reports into professional PDFs with
ReportLab:

  docs/managerial_interpretation.md -> docs/managerial_interpretation.pdf
  docs/final_report.md              -> docs/final_report.pdf

Supports the subset of Markdown used by those files: #/##/### headings,
paragraphs, bullet and numbered lists, tables, bold text, image references
(resolved relative to the markdown file), horizontal rules and links.

Design: single-hue professional palette (steel blue), Helvetica family,
A4 with symmetric 18mm margins, cover page for the final report, simple
title block for the managerial note. Fully idempotent.

Run with::

    .venv/Scripts/python scripts/build_report_pdfs.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Single-family palette: primary steel blue + tints/neutrals derived from it.
PRIMARY = colors.HexColor("#1F4E79")
PRIMARY_LIGHT = colors.HexColor("#DCE6F1")
TEXT = colors.HexColor("#1A1A1A")
MUTED = colors.HexColor("#5A6B7B")
RULE = colors.HexColor("#B8C4CE")
BG_ZEBRA = colors.HexColor("#F2F6FA")

PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
CONTENT_W = PAGE_W - 2 * MARGIN


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
def make_styles() -> dict[str, ParagraphStyle]:
    return {
        "title": ParagraphStyle(
            "title", fontName="Helvetica-Bold", fontSize=26, leading=32,
            textColor=PRIMARY, spaceAfter=6 * mm, alignment=TA_LEFT,
        ),
        "h1": ParagraphStyle(
            "h1", fontName="Helvetica-Bold", fontSize=17, leading=22,
            textColor=PRIMARY, spaceBefore=8 * mm, spaceAfter=3 * mm,
        ),
        "h2": ParagraphStyle(
            "h2", fontName="Helvetica-Bold", fontSize=13.5, leading=18,
            textColor=PRIMARY, spaceBefore=6 * mm, spaceAfter=2.5 * mm,
        ),
        "h3": ParagraphStyle(
            "h3", fontName="Helvetica-Bold", fontSize=11.5, leading=15,
            textColor=MUTED, spaceBefore=4 * mm, spaceAfter=2 * mm,
        ),
        "body": ParagraphStyle(
            "body", fontName="Helvetica", fontSize=10, leading=14,
            textColor=TEXT, spaceAfter=3 * mm,
        ),
        "bullet": ParagraphStyle(
            "bullet", fontName="Helvetica", fontSize=10, leading=14,
            textColor=TEXT, spaceAfter=2 * mm, leftIndent=6 * mm,
            bulletIndent=2 * mm,
        ),
        "number": ParagraphStyle(
            "number", fontName="Helvetica", fontSize=10, leading=14,
            textColor=TEXT, spaceAfter=2 * mm, leftIndent=7 * mm,
        ),
        "cell": ParagraphStyle(
            "cell", fontSize=9, leading=12, fontName="Helvetica", textColor=TEXT,
        ),
        "cell_head": ParagraphStyle(
            "cell_head", fontSize=9.5, leading=12, fontName="Helvetica-Bold",
            textColor=colors.white,
        ),
        "caption": ParagraphStyle(
            "caption", fontSize=8.5, leading=11, textColor=MUTED,
            alignment=TA_CENTER, spaceBefore=1.5 * mm, spaceAfter=4 * mm,
        ),
        "kicker": ParagraphStyle(
            "kicker", fontName="Helvetica-Bold", fontSize=10, textColor=MUTED,
            spaceAfter=2 * mm,
        ),
        "meta": ParagraphStyle("meta", fontSize=9, textColor=MUTED, leading=13),
    }


# ---------------------------------------------------------------------------
# Inline markdown -> ReportLab mini-markup
# ---------------------------------------------------------------------------
BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
CODE_RE = re.compile(r"`([^`]+)`")


def inline(md: str) -> str:
    s = md.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = BOLD_RE.sub(r"<b>\1</b>", s)
    s = CODE_RE.sub(r'<font face="Courier" size="9">\1</font>', s)
    # bare links
    s = re.sub(
        r"(?<![\"'>=])(https?://[^\s<)]+)",
        r'<a href="\1" color="#1F4E79"><u>\1</u></a>',
        s,
    )
    return s


# ---------------------------------------------------------------------------
# Markdown block parser -> flowables
# ---------------------------------------------------------------------------
def md_to_flowables(md_path: Path, st: dict) -> list:
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    flow: list = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()

        if not line.strip():
            i += 1
            continue

        # horizontal rule
        if re.fullmatch(r"-{3,}", line.strip()):
            flow.append(Spacer(1, 2 * mm))
            i += 1
            continue

        # headings
        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m:
            level, content = len(m.group(1)), m.group(2)
            style = {1: "h1", 2: "h2", 3: "h3"}[level]
            if level == 1 and md_path.name == "managerial_interpretation.md":
                style = "h1"
            flow.append(Paragraph(inline(content), st[style]))
            i += 1
            continue

        # image: ![alt](path)
        m = re.match(r"^!\[(.*?)\]\((.+?)\)\s*$", line)
        if m:
            alt, rel = m.group(1), m.group(2)
            img_path = (md_path.parent / rel).resolve()
            flow.extend(_image_block(img_path, alt, st))
            i += 1
            continue

        # table
        if line.lstrip().startswith("|") and i + 1 < len(lines) and re.match(
            r"^\s*\|[\s\-:|]+\|\s*$", lines[i + 1]
        ):
            tbl_lines = [line]
            i += 2
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                tbl_lines.append(lines[i].rstrip())
                i += 1
            flow.append(_table_block(tbl_lines, st))
            flow.append(Spacer(1, 3 * mm))
            continue

        # bullets
        m = re.match(r"^\s*[-*]\s+(.*)$", line)
        if m:
            flow.append(Paragraph(inline(m.group(1)), st["bullet"],
                                  bulletText="\u2022"))
            i += 1
            continue

        # numbered items
        m = re.match(r"^\s*(\d+)\.\s+(.*)$", line)
        if m:
            flow.append(Paragraph(inline(m.group(2)), st["number"],
                                  bulletText=f"{m.group(1)}."))
            i += 1
            continue

        # paragraph (merge soft-wrapped lines)
        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
            r"^(#{1,3}\s|\s*[-*]\s|\s*\d+\.\s|\||!\[|-{3,}$)", lines[i]
        ):
            para.append(lines[i].rstrip())
            i += 1
        flow.append(Paragraph(inline(" ".join(para)), st["body"]))

    return flow


def _image_block(img_path: Path, alt: str, st: dict) -> list:
    if not img_path.exists():
        return [Paragraph(f"[missing image: {alt}]", st["caption"])]
    from PIL import Image as PILImage  # noqa: PLC0415

    with PILImage.open(img_path) as im:
        w, h = im.size
    max_w = CONTENT_W
    max_h = 95 * mm
    scale = min(max_w / w, max_h / h)
    img = Image(str(img_path), width=w * scale, height=h * scale)
    img.hAlign = "CENTER"
    out = [Spacer(1, 2 * mm), img]
    if alt:
        out.append(Paragraph(alt, st["caption"]))
    return out


def _table_block(tbl_lines: list[str], st: dict) -> Table:
    def cells(row_line: str) -> list[str]:
        parts = row_line.strip().strip("|").split("|")
        return [p.strip() for p in parts]

    header = cells(tbl_lines[0])
    # tbl_lines arrives WITHOUT the markdown separator row (skipped during
    # collection), so data rows start at index 1.
    rows = [cells(r) for r in tbl_lines[1:]]

    n_cols = len(header)
    # weight-based widths; generous weight for the first (label) column
    weights = [1.6] + [1.0] * (n_cols - 1) if n_cols > 2 else [1.0] * n_cols
    total = sum(weights)
    col_widths = [CONTENT_W * w / total for w in weights]

    data = [[Paragraph(inline(c), st["cell_head"]) for c in header]]
    for r in rows:
        r = (r + [""] * n_cols)[:n_cols]
        data.append([Paragraph(inline(c), st["cell"]) for c in r])

    tbl = Table(data, colWidths=col_widths, hAlign="CENTER", repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("GRID", (0, 0), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for idx in range(1, len(data)):
        if idx % 2 == 0:
            style.append(("BACKGROUND", (0, idx), (-1, idx), BG_ZEBRA))
    tbl.setStyle(TableStyle(style))
    return tbl


# ---------------------------------------------------------------------------
# Page furniture
# ---------------------------------------------------------------------------
def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, 14 * mm, PAGE_W - MARGIN, 14 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        MARGIN, 10 * mm, "Copper Price Prediction -- Business Analytics, Sharif University of Technology"
    )
    canvas.drawRightString(PAGE_W - MARGIN, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _cover(st: dict, title: str, subtitle: str, meta_lines: list[str]) -> list:
    """Simple typographic cover: kicker, title block, rule, summary, meta."""
    flow = [
        Spacer(1, 52 * mm),
        Paragraph("BUSINESS ANALYTICS -- FINAL PROJECT", st["kicker"]),
        Spacer(1, 2 * mm),
        Paragraph(title, st["title"]),
        Spacer(1, 1 * mm),
        Paragraph(subtitle, ParagraphStyle(
            "subtitle", parent=st["body"], fontSize=13, textColor=MUTED,
            leading=18,
        )),
        Spacer(1, 8 * mm),
    ]
    rule = Table([[""]], colWidths=[70 * mm], rowHeights=[1.2])
    rule.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 1.2, PRIMARY)]))
    rule.hAlign = "LEFT"
    flow.append(rule)
    flow.append(Spacer(1, 8 * mm))
    for line in meta_lines:
        flow.append(Paragraph(line, st["meta"]))
    flow.append(PageBreak())
    return flow


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_managerial() -> Path:
    md = PROJECT_ROOT / "docs" / "managerial_interpretation.md"
    out = md.with_suffix(".pdf")
    st = make_styles()
    doc = SimpleDocTemplate(
        str(out), pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=20 * mm, bottomMargin=20 * mm,
        title="Copper Price Prediction -- Managerial Interpretation",
        author="hooman72",
        subject="Managerial interpretation of the copper forecasting models",
    )
    flow = [
        Paragraph("Managerial Interpretation", st["title"]),
        Paragraph(
            "Copper price prediction -- what the models mean for decision-making",
            st["meta"],
        ),
        Spacer(1, 4 * mm),
    ]
    flow += md_to_flowables(md, st)
    doc.build(flow, onFirstPage=_footer, onLaterPages=_footer)
    print(f"built {out}")
    return out


def build_final_report() -> Path:
    md = PROJECT_ROOT / "docs" / "final_report.md"
    out = md.with_suffix(".pdf")
    st = make_styles()
    doc = SimpleDocTemplate(
        str(out), pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=20 * mm, bottomMargin=20 * mm,
        title="Copper Price Prediction -- Final Report",
        author="hooman72",
        subject="Business Analytics final project: copper futures forecasting",
    )
    flow = _cover(
        st,
        "Copper Price Prediction",
        "Forecasting COMEX copper futures with classical ML and a foundation model",
        [
            "Business Analytics Course -- Sharif University of Technology",
            "Data: copper OHLCV 2001-2026, USD/IRR 1980-2026, fixed-income 2001-2026",
            "Code and reproducible pipeline: github.com/hooman72/cooper_price_prediction",
        ],
    )
    flow += md_to_flowables(md, st)
    doc.build(flow, onFirstPage=_footer, onLaterPages=_footer)
    print(f"built {out}")
    return out


def main() -> None:
    build_managerial()
    build_final_report()


if __name__ == "__main__":
    main()
