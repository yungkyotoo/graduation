# Social Media Use Intensity, Algorithmic Platform Architecture, Attention Difficulty, and Mood

**Undergraduate Graduation Project — Department of Information Systems**

An empirical econometric, zero-leakage machine learning, and interactive decision-support study investigating how daily social media duration, compulsive habits, algorithmic platform design, and relationship status relate to attention difficulty, sleep disruption, and affective well-being ($N = 473$, collected April–November 2022).

---

## Key Empirical & Machine Learning Findings

1. **Daily Duration & Attention Difficulty (`H1`):** Daily usage hours positively predict attention difficulty ($B = 0.189, \beta = 0.302, \text{Holm } p < .001, R^2 = 0.180$), holding across pure domain-general attention items (`Q12 + Q14`, $B = 0.168, p < .001$), university students ($N = 290$), and ordinal logistic models ($\text{OR} = 1.28\text{--}1.42$).
2. **Parallel Compulsive Mediation (`H2`):** In 5,000-resample bootstrap models, withdrawal-like **restlessness when offline (`Q11`)** ($ab = 0.104$, 95% CI $[0.074, 0.137]$) and **purposeless scrolling (`Q11/Q9`)** ($ab = 0.048$, 95% CI $[0.027, 0.073]$) account for the duration–attention relationship.
3. **Algorithmic Platform Architecture at Equal Hours (`H6` — IS Contribution):** Holding daily hours, age, gender, and relationship status constant, short-form visual platforms remain independently associated with higher attention difficulty (**TikTok:** $B = +0.299, p = .007$; **Instagram:** $B = +0.269, p = .025$), whereas **Reddit, Discord, Twitter/X, and YouTube** exhibit null effects ($p > .45$).
4. **Relationship Status Confounding (`H4`):** Apparent lower attention difficulty among married respondents ($2.77$ vs. $3.46$) disappears completely after controlling for age ($38.6$ vs. $22.3$ years) and usage time via ANCOVA ($F = 0.07, p = .930, \eta_p^2 = .000$).
5. **Zero-Leakage Machine Learning & User Typology:** Excluding all attention items from predictors, adding behavioral habit indicators increases 5-fold cross-validated **ROC-AUC from `0.667` (observable metadata) to `0.805`**, with permutation importance confirming offline restlessness as the top predictor. K-Means ($k = 3$) segments users into *Regulated / Low-Risk Users* (20.7%), *Moderate Habitual Scrollers* (38.3%), and *High-Risk Compulsive Short-Form Users* (41.0%, exhibiting an 11-fold higher TikTok adoption rate: 34% vs. 3%).

---

## Live & Offline Interactive Dashboards

- **Streamlit Cloud / Web App (`streamlit_app.py`):**
  - Deploy directly on [Streamlit Community Cloud](https://share.streamlit.io) by pointing to `streamlit_app.py`, or run locally:
    ```bash
    pip install -r requirements.txt
    streamlit run streamlit_app.py
    ```
- **100% Offline Standalone Artifact (`offline_dashboard.html`):**
  - Self-contained single HTML file (zero Python or internet connection required). Double-click `offline_dashboard.html` on any presentation computer to run live cohort filtering, in-browser OLS ANCOVA, personal risk estimation, and counterfactual *"What-If"* simulations.

---

## Repository Structure

```text
├── streamlit_app.py                  # Cloud-ready interactive Streamlit dashboard & simulator
├── offline_dashboard.html            # Zero-dependency offline interactive HTML dashboard
├── requirements.txt                  # Python package dependencies for Streamlit Cloud
├── data/
│   └── smmh.csv                      # Raw survey dataset (N = 481 -> 473 analytical sample)
├── src/
│   ├── 01_statistical_analysis.py    # Core econometric models (H1-H6) & 300-DPI figure export
│   ├── 02_robustness_checks.py       # Construct purity, subgroup, ANCOVA & ordinal logit checks
│   ├── 03_ml_and_clustering.py       # 5-Fold CV zero-leakage ML, permutation XAI & K-Means
│   ├── 05_build_thesis_docx.py       # Complete academic Word thesis builder
│   ├── 06_build_beamer_pptx.py       # LaTeX Beamer-styled 16:9 PowerPoint builder
│   └── 07_build_offline_html.py      # Standalone offline HTML dashboard generator
├── outputs/                          # Cleaned datasets, CSV summary tables & full model logs
├── figures/                          # 9 publication-ready 300-DPI figures (fig1..fig9)
└── docs/
    ├── Graduation_Project_Report_EN.docx         # Full English Graduation Project Report
    ├── Graduation_Project_Report_EN.md           # Markdown source of the report
    ├── Defense_Presentation_BeamerStyle.pptx     # 14-slide LaTeX Beamer-styled presentation
    └── Defense_Presentation_Beamer.tex           # Compilable LaTeX Beamer source (Overleaf)
```
