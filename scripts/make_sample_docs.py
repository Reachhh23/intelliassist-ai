"""Builds the sample PDF and DOCX in sample_docs/ from the text sources.

Run once:  python scripts/make_sample_docs.py
(Requires reportlab and python-docx; only needed if you want to regenerate them.)
"""
from pathlib import Path

import docx
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent / "sample_docs"
SRC = ROOT / "source_text"


def make_pdf():
    styles = getSampleStyleSheet()
    story = []
    lines = (SRC / "student_handbook.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        if line.startswith("# "):
            story += [Paragraph(line[2:], styles["Title"]), Spacer(1, 12)]
        elif line.startswith("## "):
            if line.startswith("## 5."):  # put the second half on page 2
                story.append(PageBreak())
            story += [Paragraph(line[3:], styles["Heading2"])]
        elif line.strip():
            story += [Paragraph(line, styles["BodyText"]), Spacer(1, 4)]
    SimpleDocTemplate(str(ROOT / "student_handbook.pdf"), pagesize=A4,
                      title="NIT Student Handbook 2026").build(story)


def make_docx():
    d = docx.Document()
    lines = (SRC / "remote_work_policy.txt").read_text(encoding="utf-8").splitlines()
    d.add_heading(lines[0], level=0)
    rows = []
    for line in lines[1:]:
        if "|" in line:
            rows.append([c.strip() for c in line.split("|")])
        elif line.strip() and len(line.split()) <= 4:
            d.add_heading(line.strip(), level=1)
        elif line.strip():
            d.add_paragraph(line.strip())
    table = d.add_table(rows=len(rows), cols=2)
    table.style = "Light Grid Accent 1"
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            table.cell(r, c).text = val
    d.save(ROOT / "remote_work_policy.docx")


if __name__ == "__main__":
    make_pdf()
    make_docx()
    print("Created student_handbook.pdf and remote_work_policy.docx")
