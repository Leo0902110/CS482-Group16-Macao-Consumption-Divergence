"""Render report/drafts/sec3_1_eda.md into a formatted DOCX draft.

Formatting follows the course brief: single column, 11 pt body, 1.5 line spacing,
first-line indent 2 characters; captions at 9 pt. Figures are embedded at draft
width so the section can be judged as a whole.
"""
from __future__ import annotations

import os
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MD = os.path.join(HERE, "sec3_1_eda.md")
DOCX = os.path.join(HERE, "sec3_1_eda.docx")

FIGURES = {
    "fig1": (
        os.path.join(ROOT, "outputs", "figures", "fig1_subsector_divergence.png"),
        "Figure 1  Divergence of e-payment transaction values across 15 food and retail "
        "sub-sectors in Macao (Jan 2025 – Oct 2026)",
        "Note: the index (Jan 2025 = 100) is reconstructed from the published rates; bars are the "
        "official 2026 Jan–Oct cumulative change. Source: DSEC.",
    ),
    "fig2": (
        os.path.join(ROOT, "outputs", "figures", "fig2_macro_micro_correlation.png"),
        "Figure 2  Correlation structure between macro drivers and the 15 sub-sectors "
        "(Spearman ρ, n = 22)",
        "Note: * p<0.05, ** p<0.01; blue = negative, red = positive. Source: DSEC.",
    ),
    "fig3": (
        os.path.join(ROOT, "outputs", "figures", "fig3_seasonality.png"),
        "Figure 3 (supplementary)  Seasonality of sub-sector e-payment values and the "
        "Lunar New Year effect",
        "Note: sample is the month-on-month change of 15 sub-sectors (Feb 2025 – Oct 2026). "
        "Source: DSEC.",
    ),
}
TRIGGERS = [("(Fig. 3", "fig3"), ("(Fig. 2", "fig2"), ("(Fig. 1", "fig1")]


def set_font(run, size: float = 11, bold: bool = False, color=None) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    if color is not None:
        run.font.color.rgb = color


def add_body(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.first_line_indent = Pt(22)
    for chunk in re.split(r"(\*\*.+?\*\*)", text):
        if not chunk:
            continue
        bold = chunk.startswith("**") and chunk.endswith("**")
        set_font(p.add_run(chunk[2:-2] if bold else chunk), 11, bold)


def add_figure(doc: Document, key: str) -> None:
    path, caption, note = FIGURES[key]
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=Cm(13.2))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.line_spacing = 1.0
    cap.paragraph_format.space_after = Pt(0)
    set_font(cap.add_run(caption), 9, bold=True)

    note_p = doc.add_paragraph()
    note_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note_p.paragraph_format.line_spacing = 1.0
    note_p.paragraph_format.space_after = Pt(10)
    set_font(note_p.add_run(note), 8, color=RGBColor(0x55, 0x5F, 0x6B))


def main() -> None:
    with open(MD, encoding="utf-8") as fh:
        lines = [ln.rstrip() for ln in fh]

    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(2.4)
    sec.top_margin = sec.bottom_margin = Cm(2.2)

    placed: set[str] = set()
    for line in lines:
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(8)
            set_font(p.add_run(line[2:].strip()), 14, bold=True)
        elif line.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(10)
            set_font(p.add_run(line[2:].strip()), 9, color=RGBColor(0x55, 0x5F, 0x6B))
        elif line.strip():
            add_body(doc, line.strip())
            for trigger, key in TRIGGERS:
                if trigger in line and key not in placed:
                    placed.add(key)
                    add_figure(doc, key)
                    break

    doc.save(DOCX)
    print("wrote", DOCX)
    print("figures embedded:", sorted(placed))


if __name__ == "__main__":
    main()
