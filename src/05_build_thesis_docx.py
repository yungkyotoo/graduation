"""
Builds the complete English Graduation Project Word Document (.docx)
with academic serif typography, cover page, LaTeX booktabs-style tables,
page numbers, and all 9 embedded 300-DPI figures.
Output: Graduation_Project_Report_EN.docx
"""
import os
import re
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(BASE, "Graduation_Project_Report_EN.md")
FIG_DIR = os.path.join(BASE, "figures")
DOCX_OUT = os.path.join(BASE, "Graduation_Project_Report_EN.docx")

INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*|`[^`]+`)")


def add_runs(par, text, size_pt=11.5, font_name="Georgia"):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            r = par.add_run(part[2:-2])
            r.bold = True
            r.font.name = font_name
        elif part.startswith("`") and part.endswith("`"):
            r = par.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(max(size_pt - 1.5, 9.5))
            continue
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = par.add_run(part[1:-1])
            r.italic = True
            r.font.name = font_name
        else:
            r = par.add_run(part)
            r.font.name = font_name
        r.font.size = Pt(size_pt)


def set_booktabs_borders(table):
    """Applies LaTeX booktabs horizontal borders (toprule, midrule, bottomrule, no vertical lines)."""
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for b_name in ["top", "bottom", "left", "right", "insideH", "insideV"]:
        b = OxmlElement(f"w:{b_name}")
        b.set(qn("w:val"), "none")
        borders.append(b)
    tblPr.append(borders)

    n_rows = len(table.rows)
    for r_idx, row in enumerate(table.rows):
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tcBorders = OxmlElement("w:tcBorders")
            # Top border on header row
            if r_idx == 0:
                top = OxmlElement("w:top")
                top.set(qn("w:val"), "single")
                top.set(qn("w:sz"), "12")  # 1.5 pt
                top.set(qn("w:color"), "000000")
                tcBorders.append(top)

                bot = OxmlElement("w:bottom")
                bot.set(qn("w:val"), "single")
                bot.set(qn("w:sz"), "6")   # 0.75 pt midrule
                bot.set(qn("w:color"), "000000")
                tcBorders.append(bot)
            elif r_idx == n_rows - 1:
                bot = OxmlElement("w:bottom")
                bot.set(qn("w:val"), "single")
                bot.set(qn("w:sz"), "12")  # 1.5 pt bottomrule
                bot.set(qn("w:color"), "000000")
                tcBorders.append(bot)
            tcPr.append(tcBorders)

            tcMar = OxmlElement("w:tcMar")
            for side, val in [("top", 70), ("bottom", 70), ("left", 100), ("right", 100)]:
                node = OxmlElement(f"w:{side}")
                node.set(qn("w:w"), str(val))
                node.set(qn("w:type"), "dxa")
                tcMar.append(node)
            tcPr.append(tcMar)


def add_page_number_footer(doc):
    for section in doc.sections:
        footer = section.footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.font.name = "Georgia"
        run.font.size = Pt(10)
        fld1 = OxmlElement("w:fldChar")
        fld1.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = "PAGE"
        fld2 = OxmlElement("w:fldChar")
        fld2.set(qn("w:fldCharType"), "end")
        run._r.append(fld1)
        run._r.append(instr)
        run._r.append(fld2)


def add_cover_page(doc, title_text):
    for _ in range(2):
        doc.add_paragraph()
    p_univ = doc.add_paragraph()
    p_univ.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(p_univ, "**[UNIVERSITY NAME]**", size_pt=14)

    p_dept = doc.add_paragraph()
    p_dept.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(p_dept, "**DEPARTMENT OF INFORMATION SYSTEMS**", size_pt=12)

    p_type = doc.add_paragraph()
    p_type.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_type.paragraph_format.space_before = Pt(24)
    add_runs(p_type, "UNDERGRADUATE GRADUATION PROJECT", size_pt=11.5)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(36)
    p_title.paragraph_format.space_after = Pt(36)
    p_title.paragraph_format.line_spacing = 1.3
    add_runs(p_title, f"**{title_text}**", size_pt=15)

    for _ in range(3):
        doc.add_paragraph()

    for meta_line in [
        "**Author:** [Student Full Name]",
        "**Student ID:** [Student Number]",
        "**Project Advisor:** [Advisor Title & Full Name]",
        "**Date:** December 2026",
    ]:
        pm = doc.add_paragraph()
        pm.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pm.paragraph_format.space_after = Pt(6)
        add_runs(pm, meta_line, size_pt=11.5)

    doc.add_page_break()


def build():
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.6)
        section.right_margin = Cm(2.5)

    st = doc.styles["Normal"]
    st.font.name = "Georgia"
    st.font.size = Pt(11.5)
    st.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
    st.paragraph_format.line_spacing = 1.3
    st.paragraph_format.space_after = Pt(6)

    add_page_number_footer(doc)

    lines = open(MD_PATH, encoding="utf-8").read().splitlines()
    title_text = "Social Media Use Intensity, Algorithmic Platform Architecture, Attention Difficulty, and Mood"
    start_idx = 0
    if lines and lines[0].startswith("# "):
        title_text = lines[0][2:].strip()
        start_idx = 1

    add_cover_page(doc, title_text)

    i = start_idx
    while i < len(lines):
        line = lines[i].rstrip()
        s = line.strip()
        if not s or s == "---":
            i += 1
            continue

        if s == "[[PAGEBREAK]]":
            doc.add_page_break()
            i += 1
            continue

        fig_match = re.match(r"^\[\[FIGURE:([^|]+)\|(.+)\]\]$", s)
        if fig_match:
            fname, caption = fig_match.group(1).strip(), fig_match.group(2).strip()
            fpath = os.path.join(FIG_DIR, fname)
            if os.path.exists(fpath):
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(10)
                p_img.paragraph_format.space_after = Pt(4)
                p_img.add_run().add_picture(fpath, width=Cm(15.2))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_after = Pt(12)
                add_runs(p_cap, f"*{caption}*", size_pt=10)
            i += 1
            continue

        m_h = re.match(r"^(#{1,4})\s+(.*)", s)
        if m_h:
            level = min(len(m_h.group(1)), 3)
            htext = m_h.group(2)
            # Start major chapters (## 1. .. ## 7. and ## References) with clean spacing
            if level == 2 and re.match(r"^([2-7]\.|References)", htext):
                doc.add_paragraph()
            p_h = doc.add_paragraph()
            p_h.paragraph_format.keep_with_next = True
            p_h.paragraph_format.space_before = Pt(14 if level == 2 else 10)
            p_h.paragraph_format.space_after = Pt(5)
            h_size = 13.5 if level == 2 else 11.8
            add_runs(p_h, f"**{htext}**", size_pt=h_size)
            i += 1
            continue

        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            ncol = max(len(r) for r in rows)
            t = doc.add_table(rows=len(rows), cols=ncol)
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = True
            for ri, r in enumerate(rows):
                for ci in range(ncol):
                    cell = t.cell(ri, ci)
                    cell.text = ""
                    txt = r[ci] if ci < len(r) else ""
                    par = cell.paragraphs[0]
                    par.paragraph_format.line_spacing = 1.12
                    par.paragraph_format.space_after = Pt(1)
                    if ci > 0:
                        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    add_runs(par, f"**{txt}**" if ri == 0 else txt, size_pt=9.8)
            set_booktabs_borders(t)
            continue

        # Table captions (*Table X. ...*)
        if s.startswith("*Table ") and s.endswith("*"):
            p_tc = doc.add_paragraph()
            p_tc.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_tc.paragraph_format.space_before = Pt(4)
            p_tc.paragraph_format.space_after = Pt(12)
            add_runs(p_tc, s, size_pt=10)
            i += 1
            continue

        m_b = re.match(r"^(\s*)[-*]\s+(.*)", line)
        if m_b:
            par = doc.add_paragraph(style="List Bullet")
            par.paragraph_format.line_spacing = 1.22
            par.paragraph_format.space_after = Pt(4)
            add_runs(par, m_b.group(2), size_pt=11)
            i += 1
            continue

        m_n = re.match(r"^\s*(\d+)\.\s+(.*)", line)
        if m_n:
            par = doc.add_paragraph(style="List Number")
            par.paragraph_format.line_spacing = 1.22
            par.paragraph_format.space_after = Pt(4)
            add_runs(par, m_n.group(2), size_pt=11)
            i += 1
            continue

        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(par, s, size_pt=11.5)
        i += 1

    doc.save(DOCX_OUT)
    print("Saved thesis DOCX:", DOCX_OUT)


if __name__ == "__main__":
    build()
