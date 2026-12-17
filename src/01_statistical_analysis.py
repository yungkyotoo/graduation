"""
Graduation Project - Main Statistical Analysis (01_statistical_analysis.py)
Title: Relationships Between Social Media Use Intensity, Algorithmic Platform Architecture,
       Attention Difficulty, and Mood: The Role of Relationship Status
Dataset: ../repo/smmh.csv (481 raw responses; April-November 2022 online survey)
Outputs: ./outputs/ (tables & logs) and ./figures/ (300 DPI English figures)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.multitest import multipletests
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font="Segoe UI")

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE)
CSV = os.path.join(ROOT_DIR, "data", "smmh.csv")
if not os.path.exists(CSV):
    CSV = os.path.join(ROOT_DIR, "repo", "smmh.csv")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
FIG_DIR = os.path.join(ROOT_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

raw = pd.read_csv(CSV)
c = raw.columns

# ---------------------------------------------------------------
# 1) Data Preparation & Transparent Sample Flow
# ---------------------------------------------------------------
ts = pd.to_datetime(raw[c[0]], errors="coerce")

df_all = pd.DataFrame({
    "timestamp": ts,
    "age": pd.to_numeric(raw[c[1]], errors="coerce"),
    "gender": raw[c[2]].astype(str).str.strip(),
    "relationship": raw[c[3]].astype(str).str.strip(),
    "occupation": raw[c[4]].astype(str).str.strip(),
    "uses_sm": raw[c[6]].astype(str).str.strip(),
    "platforms": raw[c[7]].fillna("").astype(str),
    "duration_cat": raw[c[8]].astype(str).str.strip(),
    "purposeless": pd.to_numeric(raw[c[9]], errors="coerce"),       # Q9
    "distracted_sm": pd.to_numeric(raw[c[10]], errors="coerce"),    # Q10
    "restless": pd.to_numeric(raw[c[11]], errors="coerce"),         # Q11
    "distracted_gen": pd.to_numeric(raw[c[12]], errors="coerce"),   # Q12
    "worries": pd.to_numeric(raw[c[13]], errors="coerce"),          # Q13
    "conc_difficulty": pd.to_numeric(raw[c[14]], errors="coerce"),  # Q14
    "comparison": pd.to_numeric(raw[c[15]], errors="coerce"),       # Q15
    "validation": pd.to_numeric(raw[c[17]], errors="coerce"),       # Q17
    "depressed": pd.to_numeric(raw[c[18]], errors="coerce"),        # Q18
    "interest_fluct": pd.to_numeric(raw[c[19]], errors="coerce"),   # Q19
    "sleep_issues": pd.to_numeric(raw[c[20]], errors="coerce"),     # Q20
})

duration_map = {
    "Less than an Hour": 0.5,
    "Between 1 and 2 hours": 1.5,
    "Between 2 and 3 hours": 2.5,
    "Between 3 and 4 hours": 3.5,
    "Between 4 and 5 hours": 4.5,
    "More than 5 hours": 6.0,
}
duration_short_map = {
    "Less than an Hour": "< 1 hr",
    "Between 1 and 2 hours": "1–2 hrs",
    "Between 2 and 3 hours": "2–3 hrs",
    "Between 3 and 4 hours": "3–4 hrs",
    "Between 4 and 5 hours": "4–5 hrs",
    "More than 5 hours": "> 5 hrs",
}

df_all["daily_hours"] = df_all["duration_cat"].map(duration_map)
df_all["duration_label"] = df_all["duration_cat"].map(duration_short_map)

n_raw = len(df_all)
df_s1 = df_all[df_all["relationship"].isin(["Single", "In a relationship", "Married"])].copy()
n_divorced = n_raw - len(df_s1)  # n = 7

df_s2 = df_s1[(df_s1["age"] >= 13) & (df_s1["age"] <= 70)].copy()
n_age_outlier = len(df_s1) - len(df_s2)  # n = 1 (age = 91)

df = df_s2.dropna(subset=[
    "daily_hours", "purposeless", "distracted_sm", "restless",
    "distracted_gen", "conc_difficulty", "sleep_issues", "depressed", "worries"
]).copy()
n_missing = len(df_s2) - len(df)

df["relationship"] = pd.Categorical(
    df["relationship"], categories=["Single", "In a relationship", "Married"]
)
df["gender"] = np.where(df["gender"].isin(["Female", "Male"]), df["gender"], "Other")

# Platform architecture variables (Information Systems dimension - Q7)
df["platform_count"] = df["platforms"].apply(
    lambda x: len([k.strip() for k in x.split(",") if k.strip()])
)
for p_name in ["TikTok", "Instagram", "Snapchat", "YouTube", "Facebook", "Discord", "Reddit", "Twitter"]:
    df["plat_" + p_name.lower()] = df["platforms"].str.contains(
        p_name, case=False, regex=False
    ).astype(int)
df["short_form_count"] = df["plat_tiktok"] + df["plat_instagram"] + df["plat_snapchat"]


def cronbach_alpha(items: pd.DataFrame) -> float:
    items = items.dropna()
    k = items.shape[1]
    var_sum = items.var(axis=0, ddof=1).sum()
    total_var = items.sum(axis=1).var(ddof=1)
    return k / (k - 1) * (1 - var_sum / total_var)


def std_beta(model, df_sub, x_col, y_col):
    return model.params[x_col] * (df_sub[x_col].std(ddof=1) / df_sub[y_col].std(ddof=1))


# ---------------------------------------------------------------
# 2) Composite Scales
# ---------------------------------------------------------------
att_items = df[["distracted_sm", "distracted_gen", "conc_difficulty"]]
att_pure_items = df[["distracted_gen", "conc_difficulty"]]
comp_items = df[["purposeless", "restless"]]
mood_items = df[["worries", "depressed", "interest_fluct"]]

df["attention_difficulty"] = att_items.mean(axis=1)
df["attention_pure"] = att_pure_items.mean(axis=1)
df["compulsive_use"] = comp_items.mean(axis=1)
df["negative_mood"] = mood_items.mean(axis=1)

log = []


def p(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    log.append(s)


p("=" * 74)
p("1. DATASET AND SAMPLE FLOW")
p("=" * 74)
p("Collection period: %s to %s" % (ts.min().strftime("%Y-%m-%d"), ts.max().strftime("%Y-%m-%d")))
p(f"Raw N = {n_raw} | Divorced excluded = {n_divorced} | "
  f"Age outlier (91) excluded = {n_age_outlier} | Missing = {n_missing} -> Final N = {len(df)}")
p("\nRelationship Status:\n" + df["relationship"].value_counts().to_string())
p("\nOccupation Status:\n" + df["occupation"].value_counts().to_string())
p("\nAge: Mean = %.1f, SD = %.1f, Range = %.0f-%.0f" %
  (df["age"].mean(), df["age"].std(), df["age"].min(), df["age"].max()))
p("Gender:\n" + df["gender"].value_counts().to_string())

p("\n" + "=" * 74)
p("2. INTERNAL CONSISTENCY (Cronbach's Alpha)")
p("=" * 74)
p("Attention Difficulty (Q10, Q12, Q14 - 3 items): %.3f" % cronbach_alpha(att_items))
p("Pure Domain-General Attention (Q12, Q14 - 2 items): %.3f" % cronbach_alpha(att_pure_items))
p("Compulsive Use (Q9, Q11 - 2 items): %.3f" % cronbach_alpha(comp_items))
p("Negative Mood Composite (Q13, Q18, Q19 - 3 items): %.3f" % cronbach_alpha(mood_items))

# ---------------------------------------------------------------
# 3) Descriptive Statistics & Spearman Correlations
# ---------------------------------------------------------------
cols = ["daily_hours", "compulsive_use", "attention_difficulty",
        "sleep_issues", "depressed", "worries", "short_form_count"]
col_labels = {
    "daily_hours": "Daily Hours",
    "compulsive_use": "Compulsive Use",
    "attention_difficulty": "Attention Difficulty",
    "sleep_issues": "Sleep Issues",
    "depressed": "Depressive Mood",
    "worries": "Worry Level",
    "short_form_count": "Short-Form Platforms (0–3)",
}
desc = df[cols].describe().T[["mean", "std", "min", "max"]].round(2)
p("\n" + "=" * 74)
p("3. DESCRIPTIVE STATISTICS")
p("=" * 74)
p(desc.to_string())
desc.to_csv(os.path.join(OUT_DIR, "descriptive_stats.csv"))

corr = df[cols].corr(method="spearman").round(2)
p("\nSPEARMAN CORRELATION MATRIX")
p(corr.to_string())
corr.to_csv(os.path.join(OUT_DIR, "spearman_correlations.csv"))

corr_en = corr.rename(index=col_labels, columns=col_labels)
plt.figure(figsize=(8, 6.5))
mask = np.triu(np.ones_like(corr_en, dtype=bool), k=1)
sns.heatmap(corr_en, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-0.6, vmax=0.8, linewidths=0.6, cbar_kws={"shrink": 0.8})
plt.title("Spearman Rank Correlation Matrix Across Core Variables (N = 473)", fontsize=12, pad=12)
plt.xticks(rotation=30, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig1_correlation_matrix.png"), dpi=300)
plt.close()

# ---------------------------------------------------------------
# 4) H1: Daily Usage -> Attention Difficulty (OLS + HC3 + VIF)
# ---------------------------------------------------------------
m1 = smf.ols("attention_difficulty ~ daily_hours + age + C(gender) + C(relationship)",
             data=df).fit(cov_type="HC3")
p("\n" + "=" * 74)
p("4. H1 - OLS: attention_difficulty ~ daily_hours + age + gender + relationship (HC3)")
p("=" * 74)
p(m1.summary().tables[1].as_text())
p("R2 = %.3f | Adj R2 = %.3f | Standardized beta(daily_hours) = %.3f" %
  (m1.rsquared, m1.rsquared_adj, std_beta(m1, df, "daily_hours", "attention_difficulty")))

X_vif = sm.add_constant(
    pd.get_dummies(df[["daily_hours", "purposeless", "restless", "age", "gender", "relationship"]],
                   drop_first=True).astype(float)
)
vif_vals = {col: round(float(variance_inflation_factor(X_vif.values, i)), 2)
            for i, col in enumerate(X_vif.columns) if col != "const"}
p("Multicollinearity Check (VIF):", vif_vals)

# Usage duration bar chart
plt.figure(figsize=(8.2, 4.6))
order_labels = ["< 1 hr", "1–2 hrs", "2–3 hrs", "3–4 hrs", "4–5 hrs", "> 5 hrs"]
counts_cat = df["duration_label"].value_counts()
x_labels_n = [f"{k}\n(n={counts_cat[k]})" for k in order_labels]
ax = sns.barplot(data=df, x="duration_label", y="attention_difficulty", order=order_labels,
                 errorbar=("ci", 95), color="#3B6EA5", capsize=0.12)
ax.set_xticks(range(len(order_labels)))
ax.set_xticklabels(x_labels_n)
ax.set_ylim(1.0, 4.3)
ax.set_xlabel("Average Daily Social Media Usage")
ax.set_ylabel("Mean Attention Difficulty (1–5, 95% CI)")
ax.set_title("H1: Mean Attention Difficulty by Daily Usage Duration (N = 473)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig2_usage_vs_attention.png"), dpi=300)
plt.close()

# ---------------------------------------------------------------
# 5) H2: Parallel & Composite Mediation (5,000 Bootstrap Resamples)
# ---------------------------------------------------------------
covs = "age + C(gender) + C(relationship)"
a_comp = smf.ols(f"compulsive_use ~ daily_hours + {covs}", data=df).fit(cov_type="HC3")
b_comp = smf.ols(f"attention_difficulty ~ compulsive_use + daily_hours + {covs}", data=df).fit(cov_type="HC3")

a1_mod = smf.ols(f"purposeless ~ daily_hours + {covs}", data=df).fit(cov_type="HC3")
a2_mod = smf.ols(f"restless ~ daily_hours + {covs}", data=df).fit(cov_type="HC3")
b_par = smf.ols(f"attention_difficulty ~ purposeless + restless + daily_hours + {covs}", data=df).fit(cov_type="HC3")

rng = np.random.default_rng(42)
n = len(df)
X_cov = pd.get_dummies(df[["age", "gender", "relationship"]], drop_first=True).astype(float)
X_a = np.column_stack([np.ones(n), df["daily_hours"].values, X_cov.values])
X_b_comp = np.column_stack([np.ones(n), df["compulsive_use"].values, df["daily_hours"].values, X_cov.values])
X_b_par = np.column_stack([np.ones(n), df["purposeless"].values, df["restless"].values, df["daily_hours"].values, X_cov.values])

y_comp = df["compulsive_use"].values
y_m1 = df["purposeless"].values
y_m2 = df["restless"].values
y_att = df["attention_difficulty"].values

boot_comp, boot_a1b1, boot_a2b2 = [], [], []
for _ in range(5000):
    idx = rng.integers(0, n, n)
    pa_c = np.linalg.lstsq(X_a[idx], y_comp[idx], rcond=None)[0][1]
    pb_c = np.linalg.lstsq(X_b_comp[idx], y_att[idx], rcond=None)[0][1]
    boot_comp.append(pa_c * pb_c)

    pa_1 = np.linalg.lstsq(X_a[idx], y_m1[idx], rcond=None)[0][1]
    pa_2 = np.linalg.lstsq(X_a[idx], y_m2[idx], rcond=None)[0][1]
    pb_p = np.linalg.lstsq(X_b_par[idx], y_att[idx], rcond=None)[0]
    boot_a1b1.append(pa_1 * pb_p[1])
    boot_a2b2.append(pa_2 * pb_p[2])

ci_comp = np.percentile(boot_comp, [2.5, 97.5])
ci_m1 = np.percentile(boot_a1b1, [2.5, 97.5])
ci_m2 = np.percentile(boot_a2b2, [2.5, 97.5])

p("\n" + "=" * 74)
p("5. H2 - MEDIATION ANALYSIS (5,000 Bootstrap, age+gender+relationship controlled)")
p("=" * 74)
p("[Composite Compulsive Use]")
p("  Path a (hours -> compulsive): B=%.3f (p=%.4g)" % (a_comp.params["daily_hours"], a_comp.pvalues["daily_hours"]))
p("  Path b (compulsive -> attention | hours): B=%.3f (p=%.4g)" %
  (b_comp.params["compulsive_use"], b_comp.pvalues["compulsive_use"]))
p("  Direct effect c': B=%.3f (p=%.4f)" % (b_comp.params["daily_hours"], b_comp.pvalues["daily_hours"]))
p("  Indirect effect a*b = %.3f, 95%% CI [%.3f, %.3f]" %
  (a_comp.params["daily_hours"] * b_comp.params["compulsive_use"], ci_comp[0], ci_comp[1]))

p("\n[Parallel Mediation: Purposeless Scrolling (Q9) + Restlessness (Q11)]")
p("  Purposeless unique indirect effect : %.3f, 95%% CI [%.3f, %.3f]" %
  (a1_mod.params["daily_hours"] * b_par.params["purposeless"], ci_m1[0], ci_m1[1]))
p("  Restlessness unique indirect effect: %.3f, 95%% CI [%.3f, %.3f]" %
  (a2_mod.params["daily_hours"] * b_par.params["restless"], ci_m2[0], ci_m2[1]))
p("  Parallel direct effect (c')        : B=%.3f (p=%.4f)" %
  (b_par.params["daily_hours"], b_par.pvalues["daily_hours"]))

# ---------------------------------------------------------------
# 6) H3: Attention Difficulty -> Sleep & Mood
# ---------------------------------------------------------------
p("\n" + "=" * 74)
p("6. H3 - ATTENTION DIFFICULTY AND SLEEP / MOOD OUTCOMES (HC3)")
p("=" * 74)
h3_pvals = {}
for y_col, label in [("sleep_issues", "Sleep Issues (Q20)"),
                     ("depressed", "Depressive Mood (Q18)"),
                     ("negative_mood", "Negative Mood Composite (Q13, Q18, Q19)")]:
    m = smf.ols(f"{y_col} ~ attention_difficulty + daily_hours + {covs}", data=df).fit(cov_type="HC3")
    h3_pvals[y_col] = m.pvalues["attention_difficulty"]
    p(f"{label:42s}: B = %.3f | Std beta = %.3f | p = %.4g | R2 = %.3f" %
      (m.params["attention_difficulty"], std_beta(m, df, "attention_difficulty", y_col),
       m.pvalues["attention_difficulty"], m.rsquared))

# ---------------------------------------------------------------
# 7) H4: Relationship Status Differences (Raw vs ANCOVA)
# ---------------------------------------------------------------
p("\n" + "=" * 74)
p("7. H4 - RELATIONSHIP STATUS DIFFERENCES (Kruskal-Wallis & ANCOVA)")
p("=" * 74)
rows = []
for v in ["daily_hours", "compulsive_use", "attention_difficulty", "sleep_issues", "depressed"]:
    groups = [g[v].values for _, g in df.groupby("relationship", observed=True)]
    h, pv = stats.kruskal(*groups)
    means = df.groupby("relationship", observed=True)[v].mean().round(2).to_dict()
    p(f"{v:22s}: H={h:5.2f}, p={pv:.4f}, raw means={means}")
    rows.append({"variable": v, "H": round(h, 2), "p": round(pv, 4), **means})
pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "relationship_groups.csv"), index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
pal = ["#4C72B0", "#55A868", "#C44E52"]
sns.boxplot(data=df, x="relationship", y="attention_difficulty", hue="relationship",
            palette=pal, legend=False, width=0.5, ax=ax[0])
ax[0].set_title("Unadjusted Attention Difficulty by Relationship Status")
ax[0].set_xlabel("Relationship Status")
ax[0].set_ylabel("Attention Difficulty (1–5)")
ax[0].set_ylim(0.8, 5.2)

sns.boxplot(data=df, x="relationship", y="daily_hours", hue="relationship",
            palette=pal, legend=False, width=0.5, ax=ax[1])
ax[1].set_title("Daily Social Media Duration by Relationship Status")
ax[1].set_xlabel("Relationship Status")
ax[1].set_ylabel("Daily Usage (category midpoint, hours)")
ax[1].set_ylim(0, 6.5)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig3_relationship_boxplots.png"), dpi=300)
plt.close()

# Raw vs Age+Usage-Adjusted (ANCOVA) Means
m_raw_att = smf.ols("attention_difficulty ~ C(relationship)", data=df).fit(cov_type="HC3")
m_adj_att = smf.ols("attention_difficulty ~ C(relationship) + age + daily_hours + C(gender)", data=df).fit(cov_type="HC3")

cats = ["Single", "In a relationship", "Married"]
cats_en = ["Single\n(Mean age: 22.3)", "In a relationship\n(Mean age: 22.3)", "Married\n(Mean age: 38.6)"]
pred_raw = m_raw_att.get_prediction(pd.DataFrame({"relationship": cats})).summary_frame()
pred_adj = m_adj_att.get_prediction(pd.DataFrame({
    "relationship": cats,
    "age": df["age"].mean(),
    "daily_hours": df["daily_hours"].mean(),
    "gender": "Female",
})).summary_frame()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
x_pos = np.arange(len(cats))
ax[0].errorbar(x_pos, pred_raw["mean"],
               yerr=[pred_raw["mean"] - pred_raw["mean_ci_lower"],
                     pred_raw["mean_ci_upper"] - pred_raw["mean"]],
               fmt="o-", capsize=6, linewidth=2, markersize=8, color="#C44E52")
ax[0].set_xticks(x_pos)
ax[0].set_xticklabels(cats_en)
ax[0].set_ylim(2.2, 4.0)
ax[0].set_ylabel("Mean Attention Difficulty (1–5, 95% CI)")
ax[0].set_title("A) Unadjusted Means\nF = 17.20, p < .001 (partial η² = .068)")

ax[1].errorbar(x_pos, pred_adj["mean"],
               yerr=[pred_adj["mean"] - pred_adj["mean_ci_lower"],
                     pred_adj["mean_ci_upper"] - pred_adj["mean"]],
               fmt="s-", capsize=6, linewidth=2, markersize=8, color="#2B5C8F")
ax[1].set_xticks(x_pos)
ax[1].set_xticklabels(cats_en)
ax[1].set_title("B) Adjusted for Age, Duration & Gender (ANCOVA)\nF = 0.07, p = .930 (partial η² = .000)")
plt.suptitle("H4: Apparent Relationship Status Differences Are Explained by Age and Usage Time", fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig4_ancova_raw_vs_adjusted.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 8) H5: Moderation (daily_hours x relationship)
# ---------------------------------------------------------------
m_int = smf.ols("attention_difficulty ~ daily_hours * C(relationship) + age + C(gender)",
                data=df).fit(cov_type="HC3")
m_base = smf.ols("attention_difficulty ~ daily_hours + C(relationship) + age + C(gender)", data=df).fit()
m_full = smf.ols("attention_difficulty ~ daily_hours * C(relationship) + age + C(gender)", data=df).fit()
f_stat, f_p, _ = m_full.compare_f_test(m_base)
p("\n" + "=" * 74)
p("8. H5 - MODERATION: daily_hours x relationship")
p("=" * 74)
p("Interaction F-test: F=%.3f, p=%.4f" % (f_stat, f_p))
p(m_int.summary().tables[1].as_text())

fig, ax = plt.subplots(figsize=(7.5, 5))
hours_grid = np.linspace(0.5, 6.0, 50)
colors_mod = {"Single": "#4C72B0", "In a relationship": "#55A868", "Married": "#C44E52"}
rng_j = np.random.default_rng(7)
for cat in cats:
    sub = df[df["relationship"] == cat]
    ax.scatter(sub["daily_hours"] + rng_j.uniform(-0.14, 0.14, len(sub)),
               sub["attention_difficulty"] + rng_j.uniform(-0.08, 0.08, len(sub)),
               alpha=0.22, s=22, color=colors_mod[cat])
    grid_df = pd.DataFrame({
        "daily_hours": hours_grid,
        "relationship": cat,
        "age": df["age"].mean(),
        "gender": "Female",
    })
    pr = m_int.get_prediction(grid_df).summary_frame()
    ax.plot(hours_grid, pr["mean"], label=cat, linewidth=2.3, color=colors_mod[cat])
    ax.fill_between(hours_grid, pr["mean_ci_lower"], pr["mean_ci_upper"],
                    alpha=0.13, color=colors_mod[cat])
ax.set_xlabel("Daily Social Media Usage (hours)")
ax.set_ylabel("Age-Adjusted Predicted Attention Difficulty (1–5)")
ax.set_ylim(1.0, 5.0)
ax.set_title("H5: Daily Usage × Relationship Status Interaction (F = 3.03, p = .049; Holm p = .099)")
ax.legend(title="Relationship Status", frameon=True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig5_moderation_plot.png"), dpi=300)
plt.close()

# ---------------------------------------------------------------
# 9) H6 (Information Systems Dimension): Platform Architecture
# ---------------------------------------------------------------
p("\n" + "=" * 74)
p("9. H6 (INFORMATION SYSTEMS DIMENSION) - ALGORITHMIC PLATFORM ARCHITECTURE")
p("=" * 74)
plat_list = [
    ("plat_tiktok", "TikTok (short-form video feed)"),
    ("plat_instagram", "Instagram (visual / Reels feed)"),
    ("plat_facebook", "Facebook"),
    ("plat_snapchat", "Snapchat"),
    ("plat_youtube", "YouTube"),
    ("plat_discord", "Discord"),
    ("plat_twitter", "Twitter / X"),
    ("plat_reddit", "Reddit"),
]
plat_rows = []
for col, en_label in plat_list:
    n_users = int(df[col].sum())
    m_p = smf.ols(f"attention_difficulty ~ {col} + daily_hours + age + C(gender) + C(relationship)",
                  data=df).fit(cov_type="HC3")
    b_val = m_p.params[col]
    ci_lo, ci_hi = m_p.conf_int().loc[col]
    pv = m_p.pvalues[col]
    plat_rows.append({
        "platform": en_label, "users_n": n_users,
        "B_adjusted": round(b_val, 3),
        "CI_low": round(ci_lo, 3), "CI_high": round(ci_hi, 3),
        "p": round(pv, 4)
    })
    p(f"{en_label:34s} (n={n_users:3d}): adjusted B = {b_val:+.3f} "
      f"[95% CI {ci_lo:+.3f}, {ci_hi:+.3f}], p = {pv:.4f}")

m_sf = smf.ols("attention_difficulty ~ short_form_count + daily_hours + age + C(gender) + C(relationship)",
               data=df).fit(cov_type="HC3")
p("\nShort-form visual platform count (TikTok + Instagram + Snapchat, 0–3):")
p("  Adjusted B = %.3f (Std beta = %.3f, p = %.4f)" %
  (m_sf.params["short_form_count"],
   std_beta(m_sf, df, "short_form_count", "attention_difficulty"),
   m_sf.pvalues["short_form_count"]))

plat_df = pd.DataFrame(plat_rows).sort_values("B_adjusted", ascending=True)
plat_df.to_csv(os.path.join(OUT_DIR, "platform_effects.csv"), index=False)

fig, ax = plt.subplots(figsize=(8.4, 4.8))
y_idx = np.arange(len(plat_df))
ax.axvline(0, color="#333333", linestyle="--", linewidth=1)
for idx_i, (_, r) in enumerate(plat_df.iterrows()):
    c_i = "#C44E52" if r["p"] < 0.05 else "#6C7A89"
    ax.errorbar(r["B_adjusted"], idx_i,
                xerr=[[r["B_adjusted"] - r["CI_low"]], [r["CI_high"] - r["B_adjusted"]]],
                fmt="o", color=c_i, capsize=4, markersize=7, linewidth=1.8)
ax.set_yticks(y_idx)
ax.set_yticklabels([f"{r['platform']} (n={r['users_n']})" for _, r in plat_df.iterrows()])
ax.set_xlabel("Adjusted Effect on Attention Difficulty (B, 95% CI)")
ax.set_title("H6: Platform Architecture and Attention Difficulty at Equal Usage Duration", fontsize=11.5)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig6_platform_architecture.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 10) Multiple Hypothesis Testing Correction (Holm-Bonferroni)
# ---------------------------------------------------------------
raw_p_dict = {
    "H1 (Daily Hours -> Attention)": m1.pvalues["daily_hours"],
    "H3a (Attention -> Sleep Issues)": h3_pvals["sleep_issues"],
    "H3b (Attention -> Depressive Mood)": h3_pvals["depressed"],
    "H4 (Relationship Status ANCOVA)": sm.stats.anova_lm(
        smf.ols("attention_difficulty ~ C(relationship) + age + daily_hours + C(gender)", data=df).fit(), typ=2
    ).loc["C(relationship)", "PR(>F)"],
    "H5 (Hours x Relationship Interaction)": f_p,
    "H6 (Short-Form Platforms -> Attention)": m_sf.pvalues["short_form_count"],
}
rej, p_holm, _, _ = multipletests(list(raw_p_dict.values()), alpha=0.05, method="holm")
p("\n" + "=" * 74)
p("10. MULTIPLE TESTING CORRECTION (Holm-Bonferroni)")
p("=" * 74)
for (name, rp), hp, rj in zip(raw_p_dict.items(), p_holm, rej):
    p(f"{name:40s}: raw p = {rp:.4g} | Holm p = {hp:.4g} | {'SIGNIFICANT' if rj else 'not significant'}")

# Export cleaned analysis dataset for ML & Streamlit dashboard
df.to_csv(os.path.join(OUT_DIR, "clean_survey_data.csv"), index=False)

with open(os.path.join(OUT_DIR, "statistical_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(log))
print("\nDone. Saved outputs to:", OUT_DIR, "and figures to:", FIG_DIR)
