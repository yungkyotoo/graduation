"""
Builds a 14-slide Widescreen (16:9) English Defense Presentation (.pptx)
engineered with authentic LaTeX Beamer (Madrid / infolines) academic styling:
  - Top section navigation bar with active section highlighting
  - Deep Oxford/Royal Navy frametitle banner
  - Beamer Block, ExampleBlock, and AlertBlock containers
  - Proportional, distortion-free 300-DPI figure embedding (using PIL dimensions)
  - LaTeX booktabs-style horizontal-rule tables
  - 3-part Beamer infolines footer [Author | Short Title | Date & Slide k/N]
  - Concise speaker notes on every slide for Presenter View
Output: Defense_Presentation_BeamerStyle.pptx
"""
import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement

BASE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE, "figures")
PPTX_OUT = os.path.join(BASE, "Defense_Presentation_BeamerStyle.pptx")

# Beamer Madrid / Academic Palette
NAVY_DARK = RGBColor(0x0D, 0x1F, 0x3C)
NAVY_MAIN = RGBColor(0x1A, 0x36, 0x5D)
NAVY_MID = RGBColor(0x2B, 0x4C, 0x7E)
SLATE_MUTED = RGBColor(0x8A, 0x9F, 0xBD)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_DARK = RGBColor(0x14, 0x18, 0x1F)
TEXT_MUTED = RGBColor(0x4A, 0x55, 0x68)

BLOCK_HDR = RGBColor(0x1A, 0x36, 0x5D)
BLOCK_BG = RGBColor(0xF2, 0xF5, 0xFA)
BLOCK_BDR = RGBColor(0xC5, 0xD1, 0xE3)

EX_HDR = RGBColor(0x1E, 0x56, 0x31)
EX_BG = RGBColor(0xF2, 0xF8, 0xF4)
EX_BDR = RGBColor(0xBF, 0xD8, 0xC6)

AL_HDR = RGBColor(0x8B, 0x1E, 0x24)
AL_BG = RGBColor(0xFD, 0xF3, 0xF3)
AL_BDR = RGBColor(0xE4, 0xC1, 0xC3)

FONT_SERIF = "Georgia"
SECTIONS = [
    "1. Motivation & Theory",
    "2. Data & Methods",
    "3. Econometric Results",
    "4. ML & User Profiles",
    "5. System & Design",
]
TOTAL_SLIDES = 14


def set_cell_border(cell, top=None, bottom=None):
    """Applies booktabs-style horizontal borders in PowerPoint XML."""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ["a:lnL", "a:lnR", "a:lnT", "a:lnB"]:
        existing = tcPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}" + tag.split(":")[1])
        if existing is not None:
            tcPr.remove(existing)

    def make_ln(tag_local, width_emu, hex_rgb=None):
        ln = OxmlElement(f"a:{tag_local}")
        ln.set("w", str(width_emu))
        if hex_rgb is None:
            ln.append(OxmlElement("a:noFill"))
        else:
            sf = OxmlElement("a:solidFill")
            clr = OxmlElement("a:srgbClr")
            clr.set("val", hex_rgb)
            sf.append(clr)
            ln.append(sf)
        return ln

    tcPr.append(make_ln("lnL", 0, None))
    tcPr.append(make_ln("lnR", 0, None))
    tcPr.append(make_ln("lnT", top[0], top[1]) if top else make_ln("lnT", 0, None))
    tcPr.append(make_ln("lnB", bottom[0], bottom[1]) if bottom else make_ln("lnB", 0, None))


def add_rect(slide, x, y, w, h, fill_rgb, line_rgb=None, line_pt=0.75):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_rgb
    if line_rgb is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_rgb
        shp.line.width = Pt(line_pt)
    shp.shadow.inherit = False
    return shp


def add_beamer_chrome(slide, slide_num, section_idx, title, subtitle=None):
    # 1) Top Section Navigation Bar
    add_rect(slide, 0, 0, 13.333, 0.30, NAVY_DARK)
    sec_w = 12.6 / len(SECTIONS)
    for idx, sec_name in enumerate(SECTIONS):
        tb = slide.shapes.add_textbox(Inches(0.36 + idx * sec_w), Inches(0.02), Inches(sec_w), Inches(0.26))
        tf = tb.text_frame
        tf.word_wrap = False
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = ("● " if idx == section_idx else "○ ") + sec_name
        r.font.name = FONT_SERIF
        r.font.size = Pt(9.2)
        r.font.bold = (idx == section_idx)
        r.font.color.rgb = WHITE if idx == section_idx else SLATE_MUTED

    # 2) Frametitle Banner
    hdr_h = 0.68 if subtitle else 0.58
    add_rect(slide, 0, 0.30, 13.333, hdr_h, NAVY_MAIN)
    tb_t = slide.shapes.add_textbox(Inches(0.42), Inches(0.33), Inches(12.5), Inches(hdr_h - 0.05))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    p0 = tf_t.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_SERIF
    r0.font.size = Pt(18.5)
    r0.font.bold = True
    r0.font.color.rgb = WHITE
    if subtitle:
        p1 = tf_t.add_paragraph()
        r1 = p1.add_run()
        r1.text = subtitle
        r1.font.name = FONT_SERIF
        r1.font.size = Pt(10.5)
        r1.font.italic = True
        r1.font.color.rgb = RGBColor(0xD0, 0xDF, 0xF2)

    # 3) Bottom 3-zone Beamer infolines footer
    fy, fh = 7.20, 0.30
    add_rect(slide, 0.0, fy, 4.1, fh, NAVY_DARK)
    add_rect(slide, 4.1, fy, 6.233, fh, NAVY_MAIN)
    add_rect(slide, 10.333, fy, 3.0, fh, NAVY_MID)

    for fx, fw, ftxt, align in [
        (0.15, 3.85, "[Student Name]  |  Dept. of Information Systems", PP_ALIGN.LEFT),
        (4.2, 6.033, "Digital Attention, Algorithmic Feeds & Relationship Status", PP_ALIGN.CENTER),
        (10.45, 2.72, f"December 2026      {slide_num} / {TOTAL_SLIDES}", PP_ALIGN.RIGHT),
    ]:
        ftb = slide.shapes.add_textbox(Inches(fx), Inches(fy + 0.03), Inches(fw), Inches(0.24))
        fp = ftb.text_frame.paragraphs[0]
        fp.alignment = align
        fr = fp.add_run()
        fr.text = ftxt
        fr.font.name = FONT_SERIF
        fr.font.size = Pt(8.8)
        fr.font.color.rgb = WHITE


def add_beamer_block(slide, x, y, w, h, block_title, items, kind="standard", font_pt=11.5):
    if kind == "example":
        hdr_c, bg_c, bdr_c = EX_HDR, EX_BG, EX_BDR
    elif kind == "alert":
        hdr_c, bg_c, bdr_c = AL_HDR, AL_BG, AL_BDR
    else:
        hdr_c, bg_c, bdr_c = BLOCK_HDR, BLOCK_BG, BLOCK_BDR

    hdr_h = 0.34
    add_rect(slide, x, y, w, hdr_h, hdr_c)
    add_rect(slide, x, y + hdr_h, w, h - hdr_h, bg_c, line_rgb=bdr_c, line_pt=0.8)

    tb_h = slide.shapes.add_textbox(Inches(x + 0.12), Inches(y + 0.04), Inches(w - 0.24), Inches(hdr_h - 0.04))
    ph = tb_h.text_frame.paragraphs[0]
    rh = ph.add_run()
    rh.text = block_title
    rh.font.name = FONT_SERIF
    rh.font.size = Pt(11.5)
    rh.font.bold = True
    rh.font.color.rgb = WHITE

    tb_b = slide.shapes.add_textbox(Inches(x + 0.14), Inches(y + hdr_h + 0.07),
                                    Inches(w - 0.28), Inches(h - hdr_h - 0.12))
    tf = tb_b.text_frame
    tf.word_wrap = True
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(4.5)
        p.line_spacing = 1.15
        # Support "Bold lead: rest of text" cleanly
        if isinstance(item, tuple):
            lead, rest = item
            r_b = p.add_run()
            r_b.text = "▪ " + lead + " "
            r_b.font.name = FONT_SERIF
            r_b.font.size = Pt(font_pt)
            r_b.font.bold = True
            r_b.font.color.rgb = TEXT_DARK

            r_t = p.add_run()
            r_t.text = rest
            r_t.font.name = FONT_SERIF
            r_t.font.size = Pt(font_pt)
            r_t.font.color.rgb = TEXT_DARK
        else:
            r_t = p.add_run()
            r_t.text = "▪ " + item
            r_t.font.name = FONT_SERIF
            r_t.font.size = Pt(font_pt)
            r_t.font.color.rgb = TEXT_DARK


def add_fitted_image(slide, img_name, box_x, box_y, box_w, box_h):
    path = os.path.join(FIG_DIR, img_name)
    with Image.open(path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if box_w / box_h > aspect:
        draw_h = box_h
        draw_w = box_h * aspect
    else:
        draw_w = box_w
        draw_h = box_w / aspect
    cx = box_x + (box_w - draw_w) / 2.0
    cy = box_y + (box_h - draw_h) / 2.0
    slide.shapes.add_picture(path, Inches(cx), Inches(cy), width=Inches(draw_w), height=Inches(draw_h))


def add_booktabs_table(slide, x, y, w, h, headers, rows, col_widths=None, font_pt=10.2):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        for ci, cw in enumerate(col_widths):
            tbl.columns[ci].width = Inches(cw)

    all_data = [headers] + rows
    for ri, rdata in enumerate(all_data):
        for ci, val in enumerate(rdata):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = RGBColor(0xEE, 0xF3, 0xF9)
            elif ri % 2 == 1:
                cell.fill.fore_color.rgb = WHITE
            else:
                cell.fill.fore_color.rgb = RGBColor(0xF8, 0xFA, 0xFC)

            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci <= 1 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(val)
            run.font.name = FONT_SERIF
            run.font.size = Pt(font_pt)
            run.font.bold = (ri == 0)
            run.font.color.rgb = TEXT_DARK

            if ri == 0:
                set_cell_border(cell, top=(19050, "1A365D"), bottom=(12700, "1A365D"))
            elif ri == n_rows - 1:
                set_cell_border(cell, top=None, bottom=(19050, "1A365D"))
            else:
                set_cell_border(cell, top=None, bottom=None)


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # -----------------------------------------------------------
    # SLIDE 1: BEAMER TITLE PAGE
    # -----------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    add_rect(s1, 0, 0, 13.333, 0.30, NAVY_DARK)
    # Center Beamer Title Card
    card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.15), Inches(1.25), Inches(11.03), Inches(2.55))
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = NAVY_MAIN
    card.line.color.rgb = NAVY_DARK
    card.line.width = Pt(1.2)
    card.shadow.inherit = False

    tb_title = s1.shapes.add_textbox(Inches(1.45), Inches(1.48), Inches(10.43), Inches(2.15))
    tf_title = tb_title.text_frame
    tf_title.word_wrap = True
    pt0 = tf_title.paragraphs[0]
    pt0.alignment = PP_ALIGN.CENTER
    pt0.line_spacing = 1.2
    rt0 = pt0.add_run()
    rt0.text = ("Social Media Use Intensity, Algorithmic Platform Architecture,\n"
                "Attention Difficulty, and Mood")
    rt0.font.name = FONT_SERIF
    rt0.font.size = Pt(22)
    rt0.font.bold = True
    rt0.font.color.rgb = WHITE

    pt1 = tf_title.add_paragraph()
    pt1.alignment = PP_ALIGN.CENTER
    pt1.space_before = Pt(12)
    rt1 = pt1.add_run()
    rt1.text = "An Econometric, Machine Learning, and Interactive Decision-Support Study on Relationship Status"
    rt1.font.name = FONT_SERIF
    rt1.font.size = Pt(13)
    rt1.font.italic = True
    rt1.font.color.rgb = RGBColor(0xD4, 0xE2, 0xF4)

    tb_meta = s1.shapes.add_textbox(Inches(2.0), Inches(4.25), Inches(9.33), Inches(2.3))
    tf_m = tb_meta.text_frame
    for idx_m, (txt_m, sz_m, bld_m, clr_m) in enumerate([
        ("[Student Full Name]", 15.5, True, TEXT_DARK),
        ("Undergraduate Graduation Project — Department of Information Systems", 12.5, False, TEXT_MUTED),
        ("[University Name]", 12.5, False, TEXT_MUTED),
        ("Advisor: [Advisor Title & Full Name]", 12.0, False, TEXT_DARK),
        ("December 2026", 11.5, True, NAVY_MAIN),
    ]):
        pm = tf_m.paragraphs[0] if idx_m == 0 else tf_m.add_paragraph()
        pm.alignment = PP_ALIGN.CENTER
        pm.space_after = Pt(7)
        rm = pm.add_run()
        rm.text = txt_m
        rm.font.name = FONT_SERIF
        rm.font.size = Pt(sz_m)
        rm.font.bold = bld_m
        rm.font.color.rgb = clr_m

    add_rect(s1, 0.0, 7.20, 13.333, 0.30, NAVY_DARK)
    set_notes(s1, "Welcome the committee and introduce the three pillars of the project: econometric hypothesis testing (H1-H6), zero-leakage ML & K-Means user profiling, and the live Streamlit decision-support dashboard.")

    # -----------------------------------------------------------
    # SLIDE 2: MOTIVATION & RESEARCH QUESTIONS
    # -----------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_beamer_chrome(s2, 2, 0, "Problem Statement & Research Questions",
                      "From generic screen-time claims to algorithmic interface mechanics and demographic confounding")
    add_beamer_block(s2, 0.45, 1.15, 6.05, 5.75, "Motivation & Core Gaps", [
        ("Beyond the 'attention span' myth:", "Scientific attention involves sustained cognitive control, distractor filtering, and task-switching costs (Ophir et al., 2009; Ward et al., 2017)."),
        ("Not all screen time is equal:", "AI-curated short-form feeds (TikTok, Instagram Reels) deliver rapid context switching compared with text/community platforms."),
        ("Habitual vs. duration effects:", "Cue-triggered checking and offline restlessness (FoMO; Przybylski et al., 2013) may drive distraction more than raw hours."),
        ("Interpersonal confounding:", "Cross-sectional comparisons across single, partnered, and married groups risk severe confounding by age."),
    ], kind="standard", font_pt=11.3)

    add_beamer_block(s2, 6.80, 1.15, 6.08, 5.75, "Four Research Questions", [
        ("RQ1 (Duration & Mechanism):", "How strongly does daily social media duration predict attention difficulty, and do compulsive habits mediate this link?"),
        ("RQ2 (IS Platform Architecture):", "Holding daily hours and demographics constant, do short-form visual platforms carry higher attention risk?"),
        ("RQ3 (Relationship Status):", "Do single, partnered, and married groups differ independently once age and usage volume are controlled?"),
        ("RQ4 (Data Science & Artifact):", "How accurately can leakage-free ML models predict high attention risk, and how can this guide an interactive tool?"),
    ], kind="example", font_pt=11.3)
    set_notes(s2, "Highlight why an Information Systems lens is required: total hours alone miss platform architecture and habitual checking loops.")

    # -----------------------------------------------------------
    # SLIDE 3: THEORETICAL FRAMEWORK & HYPOTHESES
    # -----------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_beamer_chrome(s3, 3, 0, "Theoretical Framework & Research Hypotheses (H1–H6)",
                      "Synthesizing cognitive control, persuasive feed design, and interpersonal phubbing literature")
    add_beamer_block(s3, 0.45, 1.15, 12.43, 2.25, "Conceptual Chain Tested in This Study", [
        ("Exposure & Architecture (Daily Hours + Short-Form Algorithmic Feeds)", "→ drives Compulsive Habits (Purposeless Scrolling Q9 & Offline Restlessness Q11) → elevates Attention Difficulty (Q10, Q12, Q14) → co-occurs with Sleep Disruption (Q20) & Depressive Mood (Q18)."),
        ("Demographic Control Layer:", "Age, Gender, Occupation, and Relationship Status (testing both confounding via ANCOVA and slope moderation)."),
    ], kind="standard", font_pt=11.3)

    add_booktabs_table(
        s3, 0.45, 3.60, 12.43, 3.30,
        ["ID", "Formal Hypothesis Statement", "Theoretical Anchor"],
        [
            ["H1", "Daily social media duration positively predicts attention difficulty.", "Ophir et al. (2009); Ward et al. (2017)"],
            ["H2", "Purposeless scrolling and offline restlessness mediate duration → attention.", "Przybylski et al. (2013)"],
            ["H3", "Attention difficulty positively predicts sleep issues and depressive mood.", "Keles et al. (2020); Qu et al. (2023)"],
            ["H4", "Raw relationship status differences are confounded by age and usage time.", "Roberts & David (2016); Life-stage control"],
            ["H5", "Relationship status moderates the daily duration → attention slope.", "Exploratory interaction test (Holm-adjusted)"],
            ["H6", "Short-form visual feeds (TikTok, IG) predict higher attention difficulty at equal hours.", "Chen et al. (2023); Xie et al. (2023)"],
        ],
        col_widths=[0.85, 8.18, 3.40],
        font_pt=10.3,
    )
    set_notes(s3, "Walk briefly through H1-H6, noting that H6 anchors the Information Systems platform-architecture contribution.")

    # -----------------------------------------------------------
    # SLIDE 4: DATASET, SAMPLE FLOW & METHODOLOGY
    # -----------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_beamer_chrome(s4, 4, 1, "Dataset, Sample Selection & Three-Layer Methodology",
                      "Pre-generative-AI empirical baseline collected April 18 – November 12, 2022 (N = 473)")
    add_beamer_block(s4, 0.45, 1.15, 5.95, 5.75, "Sample Flow & Measurement Reliability", [
        ("Transparent Sample Filtering:", "481 raw responses → excluded Divorced (n = 7, small cell) and 1 implausible outlier (age = 91 student) → Final N = 473 (0 missing)."),
        ("Sample Composition:", "Single: 284 (60.0%), Married: 101 (21.4%), In a relationship: 88 (18.6%). University students: 290 (61.3%). Mean age = 25.7 (SD = 9.1)."),
        ("Attention Difficulty (3 items):", "Cronbach's α = 0.808 (Q10, Q12, Q14)."),
        ("Pure General Attention (2 items):", "Cronbach's α = 0.787 (Q12 + Q14; zero SM wording)."),
        ("Compulsive Use & Negative Mood:", "Q9 & Q11 modeled in parallel (α = 0.526); 3-item Negative Mood α = 0.747."),
    ], kind="standard", font_pt=11.0)

    add_beamer_block(s4, 6.70, 1.15, 6.18, 5.75, "Three-Layer Analytical Architecture", [
        ("Layer 1 — Econometrics & Robustness:", "HC3 robust OLS, VIF check (max = 2.33), 5,000-resample parallel bootstrap mediation, Type II ANCOVA, Ordinal Logit, and Holm-Bonferroni correction."),
        ("Layer 2 — Leakage-Free ML & Clustering:", "Stratified 5-Fold CV comparing observable metadata (Tier A) vs. behavioral profile (Tier B) across LR, RF, GB; out-of-fold Permutation Importance; K-Means user typology."),
        ("Layer 3 — Decision-Support Software:", "4-tab Streamlit + Plotly interactive web app enabling live cohort ANCOVA and personal counterfactual risk simulation."),
    ], kind="example", font_pt=11.0)
    set_notes(s4, "Emphasize two methodological details: exact collection dates (Apr-Nov 2022, right before ChatGPT) and transparent 481 -> 473 accounting.")

    # -----------------------------------------------------------
    # SLIDE 5: H1 - DAILY USAGE & ATTENTION DIFFICULTY
    # -----------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_beamer_chrome(s5, 5, 2, "H1: Daily Usage Duration and Attention Difficulty",
                      "Consistent monotonic association across OLS, ordinal logit, and pure domain-general attention")
    add_fitted_image(s5, "fig2_usage_vs_attention.png", 0.40, 1.15, 7.35, 5.75)

    add_beamer_block(s5, 7.95, 1.15, 4.93, 5.75, "Econometric & Robustness Evidence", [
        ("Primary HC3 OLS (N = 473):", "B = 0.189, SE = 0.030, p < .001 (Holm p < .001), standardized β = 0.302, R² = 0.180."),
        ("Age Effect & VIF:", "Younger users report higher difficulty (B = −0.023, p = .002). Max VIF = 2.33."),
        ("Pure Attention Check (Q12+Q14):", "Removing social-media wording preserves the effect (B = 0.168, p < .001)."),
        ("University Subgroup (N = 290):", "Remains significant (B = 0.137, p < .001)."),
        ("Ordinal Logistic Regression:", "OR = 1.28 to 1.42 per daily hour across all three items (all p < .001)."),
    ], kind="example", font_pt=10.8)
    set_notes(s5, "Point out that mean attention difficulty rises from 1.95 (<1 hr) to 3.71 (>5 hrs), and holds even when Q10 is removed.")

    # -----------------------------------------------------------
    # SLIDE 6: H2 & H3 - PARALLEL MEDIATION & SLEEP/MOOD
    # -----------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_beamer_chrome(s6, 6, 2, "H2 & H3: Compulsive Mediation and Affective Outcomes",
                      "5,000-resample bootstrap mediation controlling for age, gender, and relationship status")
    add_booktabs_table(
        s6, 0.45, 1.20, 12.43, 2.95,
        ["Mediation Model", "Mediator Variable", "Indirect Effect (ab)", "95% Bootstrap CI", "Direct Effect c' (p)"],
        [
            ["Composite Model", "Compulsive Use (Q9, Q11)", "0.153", "[0.117, 0.190]", "0.036 (.200)"],
            ["Single Mediator A", "Purposeless Scrolling (Q9)", "0.073", "[0.048, 0.103]", "0.115 (< .001)"],
            ["Single Mediator B", "Restlessness Offline (Q11)", "0.116", "[0.084, 0.150]", "0.072 (.009)"],
            ["Parallel Model", "Purposeless Scrolling (Q9)", "0.048", "[0.027, 0.073]", "0.037 (.178)"],
            ["Parallel Model", "Restlessness Offline (Q11)", "0.104", "[0.074, 0.137]", "0.037 (.178)"],
        ],
        col_widths=[2.4, 3.3, 2.1, 2.3, 2.33],
        font_pt=10.3,
    )

    add_beamer_block(s6, 0.45, 4.40, 6.05, 2.50, "H2 Interpretation: Quality Over Quantity", [
        ("Offline restlessness dominates:", "Withdrawal-like restlessness (Q11) carries more than 2× the unique indirect effect of purposeless scrolling (0.104 vs. 0.048)."),
        ("Mechanism:", "Once both compulsive habits are controlled jointly, raw duration's direct path drops to c' = 0.037 (p = .178)."),
    ], kind="standard", font_pt=10.8)

    add_beamer_block(s6, 6.80, 4.40, 6.08, 2.50, "H3 Supported: Sleep & Affective Well-Being", [
        ("Sleep Disruption (Q20):", "B = 0.408, β = 0.304, Holm p < .001 (R² = 0.146)."),
        ("Depressive Mood (Q18):", "B = 0.481, β = 0.399, Holm p < .001 (R² = 0.306)."),
        ("3-Item Negative Mood (α = .75):", "B = 0.508, β = 0.529, p < .001 (R² = 0.453)."),
    ], kind="example", font_pt=10.8)
    set_notes(s6, "Explain why testing single and parallel mediation separately resolves the low two-item alpha (0.53) transparently.")

    # -----------------------------------------------------------
    # SLIDE 7: H4 - RELATIONSHIP STATUS & AGE CONFOUNDING
    # -----------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_beamer_chrome(s7, 7, 2, "H4: Relationship Status Differences Are Confounded by Age",
                      "Why unadjusted marital comparisons mislead in cross-sectional digital behavior research")
    add_fitted_image(s7, "fig4_ancova_raw_vs_adjusted.png", 0.40, 1.15, 12.50, 3.85)

    add_beamer_block(s7, 0.45, 5.15, 12.43, 1.80, "Critical Methodological Finding (Type II ANCOVA)", [
        ("Demographic Gap:", "Married respondents average 38.6 years of age (mean usage 2.44 hrs), whereas Single and Partnered groups both average 22.3 years (3.81 and 3.98 hrs)."),
        ("Complete Collapse After Control:", "Controlling for age, usage duration, and gender reduces relationship status from F = 17.20 (p < .001, η² = .068) to F = 0.07 (p = .930, η² = .000); adding occupation gives F = 0.09 (p = .913)."),
    ], kind="alert", font_pt=10.8)
    set_notes(s7, "This visual is a highlight for Q&A: Panel A shows the naive comparison; Panel B shows a flat line once age and hours are held constant.")

    # -----------------------------------------------------------
    # SLIDE 8: H6 - ALGORITHMIC PLATFORM ARCHITECTURE (IS DIMENSION)
    # -----------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_beamer_chrome(s8, 8, 2, "H6 (IS Dimension): Algorithmic Platform Architecture",
                      "Comparing platform ecosystems at identical daily usage hours, age, gender, and relationship status")
    add_fitted_image(s8, "fig6_platform_architecture.png", 0.40, 1.15, 7.65, 5.75)

    add_beamer_block(s8, 8.20, 1.15, 4.68, 5.75, "Architecture Matters Beyond Hours", [
        ("TikTok (+0.30, p = .007):", "Users report +0.299 higher attention difficulty than non-users spending the exact same daily hours."),
        ("Instagram (+0.27, p = .025):", "Visual / Reels stream shows a +0.269 adjusted difference."),
        ("Short-Form Index (0–3):", "B = 0.154, Holm p = .009 (also significant on pure attention Q12+Q14: p = .008)."),
        ("Null Text / Community Platforms:", "Reddit (−0.09), Twitter (−0.07), YouTube (−0.07), and Discord (−0.05) show zero excess risk (all p > .45)."),
    ], kind="example", font_pt=10.8)
    set_notes(s8, "Connect directly to Information Systems: infinite short-form recommendation loops impose cognitive switching costs not seen in threaded/community tools.")

    # -----------------------------------------------------------
    # SLIDE 9: HYPOTHESIS SUMMARY & HOLM-BONFERRONI
    # -----------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_beamer_chrome(s9, 9, 2, "Summary of Econometric Hypotheses & Family-Wise Correction",
                      "Holm-Bonferroni step-down adjustment prevents false-positive moderation claims")
    add_booktabs_table(
        s9, 0.45, 1.25, 12.43, 4.15,
        ["ID", "Hypothesis Focus", "Key Estimate", "Raw p", "Holm p", "Decision"],
        [
            ["H1", "Daily Duration → Attention Difficulty", "B = 0.189 (β = 0.302)", "< .001", "< .001", "Supported"],
            ["H2", "Parallel Mediation (Q11 & Q9)", "ab_Q11 = 0.104; ab_Q9 = 0.048", "CI > 0", "—", "Supported"],
            ["H3a", "Attention → Sleep Disruption", "B = 0.408 (β = 0.304)", "< .001", "< .001", "Supported"],
            ["H3b", "Attention → Depressive Mood", "B = 0.481 (β = 0.399)", "< .001", "< .001", "Supported"],
            ["H4", "Relationship Status (Age/Hours ANCOVA)", "F = 0.07, partial η² = .000", ".930", ".930", "Age-Confounded"],
            ["H5", "Duration × Relationship Interaction", "Omnibus F = 3.03", ".049", ".099", "Rejected (Holm)"],
            ["H6", "Short-Form Feed Index → Attention", "B = 0.154 (TikTok +0.30)", ".003", ".009", "Supported"],
        ],
        col_widths=[0.85, 4.15, 2.95, 1.15, 1.15, 2.18],
        font_pt=10.2,
    )
    add_beamer_block(s9, 0.45, 5.60, 12.43, 1.35, "Why H5 Moderation Is Rejected", [
        ("Multiple-Testing Rigor:", "Although the raw interaction F-test reached p = .0494, Holm-Bonferroni correction yields p = .0988, preventing over-interpretation of small-cell noise among heavy-use married respondents."),
    ], kind="alert", font_pt=10.8)
    set_notes(s9, "Point out H5 as proof of statistical discipline: borderline p = .049 does not survive family-wise adjustment.")

    # -----------------------------------------------------------
    # SLIDE 10: ZERO-LEAKAGE ML CLASSIFICATION
    # -----------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_beamer_chrome(s10, 10, 3, "Zero-Leakage Machine Learning Risk Classification",
                      "Predicting High Attention Difficulty (score ≥ 4.0; 35.3% positive) via Stratified 5-Fold CV")
    add_fitted_image(s10, "fig7_ml_roc_curves.png", 0.40, 1.15, 7.65, 5.75)

    add_beamer_block(s10, 8.20, 1.15, 4.68, 5.75, "Tier A vs. Tier B Benchmark", [
        ("Strict Leakage Prevention:", "All attention items (Q10, Q12, Q14) excluded from X; scaling fitted strictly inside CV folds."),
        ("Tier A (Observable Metadata):", "12 demographic, duration & platform features achieve ROC-AUC = 0.667 (LR) and 0.658 (RF)."),
        ("Tier B (+ Behavioral Habits):", "Adding Q9, Q11, Q15, Q17, Q20 jumps ROC-AUC by +0.138 to 0.805 (LR) and 0.793 (RF; Bal. Acc = 74.5%)."),
        ("Pure Attention Target Check:", "Predicting Q12+Q14 ≥ 4.0 yields 5-Fold ROC-AUC = 0.785."),
    ], kind="standard", font_pt=10.8)
    set_notes(s10, "Contrast our leakage-free design with common Kaggle notebooks that include target items inside predictors.")

    # -----------------------------------------------------------
    # SLIDE 11: EXPLAINABLE AI (PERMUTATION IMPORTANCE)
    # -----------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    add_beamer_chrome(s11, 11, 3, "Explainable AI: Out-of-Fold Permutation Feature Importance",
                      "Model-agnostic validation ROC-AUC drop across 150 out-of-fold permutations")
    add_fitted_image(s11, "fig8_ml_feature_importance.png", 0.40, 1.15, 7.65, 5.75)

    add_beamer_block(s11, 8.20, 1.15, 4.68, 5.75, "Triangulation with Econometrics", [
        ("#1 Predictor — Restlessness (Q11):", "Permuting offline restlessness drops validation ROC-AUC by 0.144 (LR) and 0.099 (RF)."),
        ("Next Key Drivers:", "Purposeless scrolling (Q9), sleep disruption (Q20), upward social comparison (Q15), daily duration, and age."),
        ("Methodological Convergence:", "Unsupervised of regression assumptions, ML independently identifies the exact same proximal behavioral mechanism as H2 parallel mediation."),
    ], kind="example", font_pt=10.9)
    set_notes(s11, "Emphasize how econometric mediation and ML permutation importance converge on offline restlessness (Q11).")

    # -----------------------------------------------------------
    # SLIDE 12: K-MEANS BEHAVIORAL USER PROFILES
    # -----------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    add_beamer_chrome(s12, 12, 3, "Behavioral User Typology via K-Means Clustering",
                      "Three distinct user segments across behavioral, affective, and short-form platform dimensions")
    add_fitted_image(s12, "fig9_user_clusters_profile.png", 0.40, 1.10, 12.50, 3.80)

    add_booktabs_table(
        s12, 0.45, 5.02, 12.43, 1.95,
        ["Cluster Profile", "n (%)", "Daily Hrs", "Restless", "Attention Diff.", "Depressed", "Mean Age", "TikTok %"],
        [
            ["0. Regulated / Low-Risk Users", "98 (20.7%)", "2.09 h", "1.50", "2.01", "1.69", "32.0 yrs", "3%"],
            ["1. Moderate Habitual Scrollers", "181 (38.3%)", "3.13 h", "2.18", "3.11", "3.29", "25.3 yrs", "13%"],
            ["2. High-Risk Compulsive Users", "194 (41.0%)", "4.68 h", "3.52", "4.16", "4.01", "23.0 yrs", "34%"],
        ],
        col_widths=[3.25, 1.35, 1.25, 1.25, 1.45, 1.30, 1.33, 1.25],
        font_pt=10.0,
    )
    set_notes(s12, "Highlight the 11-fold jump in TikTok adoption from Regulated Low-Risk Users (3%) to High-Risk Compulsive Users (34%).")

    # -----------------------------------------------------------
    # SLIDE 13: SOFTWARE ARTIFACT & IS DESIGN PRINCIPLES
    # -----------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    add_beamer_chrome(s13, 13, 4, "Decision-Support Artifact & IS Interface Design Principles",
                      "Translating empirical models into working software (04_dashboard_app.py) and UI guidelines")
    add_beamer_block(s13, 0.45, 1.15, 6.05, 5.75, "Interactive Streamlit Web Application", [
        ("Tab 1 — Live Cohort Explorer:", "Dynamic subgroup filtering with real-time OLS/ANCOVA recalculation and CSV export."),
        ("Tab 2 — Personal Risk Simulator:", "Uses serialized LR + RF ensemble to compute individual risk %, cohort percentile, and nearest K-Means cluster."),
        ("Counterfactual 'What-If' Engine:", "Simulates percentage-point risk drops from notification batching, session friction, and screen-time reduction."),
        ("Quality Assurance:", "Verified via automated headless Streamlit AppTest (0 exceptions, 0 warnings)."),
    ], kind="standard", font_pt=11.0)

    add_beamer_block(s13, 6.80, 1.15, 6.08, 5.75, "Four Attention-Sensitive IS Design Guidelines", [
        ("1. Default Notification Batching:", "Directly targets offline restlessness (Q11) by replacing variable push interrupts with scheduled digests."),
        ("2. Intentional Stopping Cues:", "Inserts 15-minute session recap boundaries to disrupt automatic purposeless scrolling (Q9)."),
        ("3. One-Tap Chronological Feed Mode:", "Allows permanent opt-out from algorithmic short-form video injection on multimodal apps."),
        ("4. Scaffolded Generative AI Modes:", "Preserves active human reasoning against passive cognitive offloading."),
    ], kind="example", font_pt=11.0)
    set_notes(s13, "At this slide, you can switch to the browser for a 45-second live demo of 04_dashboard_app.py (Preset buttons + What-If bar chart).")

    # -----------------------------------------------------------
    # SLIDE 14: LIMITATIONS, GENERATIVE AI BRIDGE & CONCLUSION
    # -----------------------------------------------------------
    s14 = prs.slides.add_slide(blank)
    add_beamer_chrome(s14, 14, 4, "Limitations, Generative AI Bridge & Future Research",
                      "From pre-ChatGPT attention capture (2022) to generative AI cognitive offloading (2024–2026)")
    add_beamer_block(s14, 0.45, 1.15, 6.05, 4.35, "Study Limitations", [
        ("Cross-Sectional Design:", "Establishes robust associations rather than causal direction; reverse selection into short-form feeds is plausible."),
        ("No Direct Relationship Quality Scale:", "Dataset captures marital/relationship status rather than dyadic partner phubbing or satisfaction."),
        ("Self-Report Measures:", "Retrospective survey brackets rather than objective OS screen-time telemetry."),
    ], kind="alert", font_pt=11.0)

    add_beamer_block(s14, 6.80, 1.15, 6.08, 4.35, "Future Research: Generative AI & Dyadic Design", [
        ("Dual Cognitive Pressure:", "2022 feeds engineered attention capture; generative AI adds cognitive offloading (Abbas et al., 2024; Gerlich, 2025)."),
        ("Next-Step Longitudinal Study:", "Combine objective app telemetry + SART sustained-attention task + generative AI reliance scale + dyadic Partner Phubbing Scale."),
    ], kind="standard", font_pt=11.0)

    add_beamer_block(s14, 0.45, 5.70, 12.43, 1.25, "Core Takeaway", [
        ("Conclusion:", "Digital attention difficulty is driven less by raw hours or marital status than by withdrawal-like restlessness, purposeless checking, and short-form algorithmic feed design.   —   Thank You! Questions & Live Demo Welcome."),
    ], kind="example", font_pt=11.2)
    set_notes(s14, "Conclude concisely and invite committee questions or live exploration in the Streamlit dashboard.")

    prs.save(PPTX_OUT)
    print("Saved Beamer-style PPTX:", PPTX_OUT)


if __name__ == "__main__":
    build()
