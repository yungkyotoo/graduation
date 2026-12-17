"""
Graduation Project - Robustness & Sensitivity Checks (02_robustness_checks.py)
Tests:
  Step 1: Age confounding diagnostics
  Step 2: ANCOVA adding occupation status
  Step 3: Pure domain-general attention score (Q12 + Q14, excluding Q10)
  Step 4: Subgroup checks (Ages 18-35, University Students N=290, Q6='Yes' N=471)
  Step 5: Separate single-mediator bootstrap models (Q9 vs Q11)
  Step 6: Ordinal logistic regression & dummy-coded duration categories
  Step 7: Digital interpersonal metrics (Social Comparison Q15 & Validation Seeking Q17)
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(BASE), "outputs")
df = pd.read_csv(os.path.join(OUT_DIR, "clean_survey_data.csv"))

log = []


def p(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    log.append(s)


def header(title):
    p("\n" + "=" * 74)
    p(title)
    p("=" * 74)


header("STEP 1: AGE AS A CONFOUNDING VARIABLE")
p(df.groupby("relationship")["age"].agg(["mean", "std", "count"]).round(1).to_string())
r1, pv1 = stats.spearmanr(df["age"], df["attention_difficulty"])
r2, pv2 = stats.spearmanr(df["age"], df["daily_hours"])
p(f"\nSpearman r(age, attention_difficulty) = {r1:.3f} (p = {pv1:.4g})")
p(f"Spearman r(age, daily_hours)          = {r2:.3f} (p = {pv2:.4g})")

header("STEP 2: ANCOVA WITH AGE, DURATION, GENDER, AND OCCUPATION")
for y in ["attention_difficulty", "attention_pure", "sleep_issues", "depressed"]:
    mA = smf.ols(f"{y} ~ C(relationship)", data=df).fit()
    mB = smf.ols(f"{y} ~ C(relationship) + age + daily_hours + C(gender)", data=df).fit()
    mC = smf.ols(f"{y} ~ C(relationship) + age + daily_hours + C(gender) + C(occupation)", data=df).fit()
    aA = sm.stats.anova_lm(mA, typ=2)
    aB = sm.stats.anova_lm(mB, typ=2)
    aC = sm.stats.anova_lm(mC, typ=2)

    def peta(a, term="C(relationship)"):
        return a.loc[term, "sum_sq"] / (a.loc[term, "sum_sq"] + a.loc["Residual", "sum_sq"])

    p(f"\n{y}:")
    p("  Unadjusted               : F=%.2f, p=%.4g, partial eta2=%.3f" %
      (aA.loc["C(relationship)", "F"], aA.loc["C(relationship)", "PR(>F)"], peta(aA)))
    p("  + Age, hours, gender     : F=%.2f, p=%.4g, partial eta2=%.3f" %
      (aB.loc["C(relationship)", "F"], aB.loc["C(relationship)", "PR(>F)"], peta(aB)))
    p("  + Occupation status      : F=%.2f, p=%.4g, partial eta2=%.3f" %
      (aC.loc["C(relationship)", "F"], aC.loc["C(relationship)", "PR(>F)"], peta(aC)))

header("STEP 3: CONSTRUCT PURITY CHECK - PURE GENERAL ATTENTION (Q12 + Q14)")
m_pure1 = smf.ols("attention_pure ~ daily_hours + age + C(gender) + C(relationship)", data=df).fit(cov_type="HC3")
m_pure2 = smf.ols("attention_pure ~ short_form_count + daily_hours + age + C(gender) + C(relationship)", data=df).fit(cov_type="HC3")
p("H1 (Pure attention ~ daily_hours): B = %.3f, p = %.4g, R2 = %.3f" %
  (m_pure1.params["daily_hours"], m_pure1.pvalues["daily_hours"], m_pure1.rsquared))
p("H6 (Pure attention ~ short_form_count | daily_hours): B = %.3f, p = %.4g" %
  (m_pure2.params["short_form_count"], m_pure2.pvalues["short_form_count"]))

header("STEP 4: SUBGROUP & RESPONSE CONSISTENCY CHECKS")
for label, sub in [
    ("Ages 18-35 subgroup", df[(df["age"] >= 18) & (df["age"] <= 35)]),
    ("University students only", df[df["occupation"] == "University Student"]),
    ("Verified SM users (Q6 == 'Yes')", df[df["uses_sm"] == "Yes"]),
]:
    m_sub = smf.ols("attention_difficulty ~ daily_hours + age + C(gender) + C(relationship)",
                    data=sub).fit(cov_type="HC3")
    p(f"{label:34s} (N={len(sub):3d}): B = {m_sub.params['daily_hours']:.3f} "
      f"(p = {m_sub.pvalues['daily_hours']:.4g}), R2 = {m_sub.rsquared:.3f}")

header("STEP 5: SINGLE-MEDIATOR BOOTSTRAP MODELS (Q9 vs Q11)")
covs = "age + C(gender) + C(relationship)"
rng = np.random.default_rng(42)
N = len(df)
X_cov = pd.get_dummies(df[["age", "gender", "relationship"]], drop_first=True).astype(float)
X_a = np.column_stack([np.ones(N), df["daily_hours"].values, X_cov.values])
y_att = df["attention_difficulty"].values

for med, name in [("purposeless", "Purposeless Scrolling (Q9)"),
                  ("restless", "Restlessness When Offline (Q11)")]:
    a = smf.ols(f"{med} ~ daily_hours + {covs}", data=df).fit(cov_type="HC3")
    b = smf.ols(f"attention_difficulty ~ {med} + daily_hours + {covs}", data=df).fit(cov_type="HC3")
    y_m = df[med].values
    X_b = np.column_stack([np.ones(N), y_m, df["daily_hours"].values, X_cov.values])
    ind = []
    for _ in range(5000):
        idx = rng.integers(0, N, N)
        a_ = np.linalg.lstsq(X_a[idx], y_m[idx], rcond=None)[0][1]
        b_ = np.linalg.lstsq(X_b[idx], y_att[idx], rcond=None)[0][1]
        ind.append(a_ * b_)
    lo, hi = np.percentile(ind, [2.5, 97.5])
    p(f"\n{name}:")
    p("  a = %.3f (p=%.4g) | b = %.3f (p=%.4g) | c' = %.3f (p=%.4g)" %
      (a.params["daily_hours"], a.pvalues["daily_hours"], b.params[med], b.pvalues[med],
       b.params["daily_hours"], b.pvalues["daily_hours"]))
    p("  Indirect effect = %.3f, 95%% CI [%.3f, %.3f]" %
      (a.params["daily_hours"] * b.params[med], lo, hi))

header("STEP 6: ORDINAL LOGISTIC REGRESSION & CATEGORICAL DURATION")
X_ord = pd.get_dummies(df[["daily_hours", "age", "gender", "relationship"]],
                       columns=["gender", "relationship"], drop_first=True).astype(float)
for y, name in [("conc_difficulty", "Difficulty Concentrating (Q14)"),
                ("distracted_gen", "Easily Distracted (Q12)"),
                ("distracted_sm", "Distracted by Social Media (Q10)")]:
    mod = OrderedModel(df[y].astype(int), X_ord, distr="logit")
    res = mod.fit(method="bfgs", disp=False)
    coef = res.params["daily_hours"]
    ci = res.conf_int().loc["daily_hours"]
    p(f"{name:34s}: B={coef:.3f} (p={res.pvalues['daily_hours']:.4g}) | "
      f"OR = {np.exp(coef):.2f} [{np.exp(ci[0]):.2f}, {np.exp(ci[1]):.2f}]")

m_cat = smf.ols(
    "attention_difficulty ~ C(duration_cat, Treatment('Less than an Hour')) + age + C(gender) + C(relationship)",
    data=df
).fit(cov_type="HC3")
p("\nCategorical Duration Model (Reference: Less than an Hour):")
for k in ["Between 1 and 2 hours", "Between 2 and 3 hours", "Between 3 and 4 hours",
          "Between 4 and 5 hours", "More than 5 hours"]:
    term = f"C(duration_cat, Treatment('Less than an Hour'))[T.{k}]"
    p(f"  {k:24s}: B = +{m_cat.params[term]:.3f} (p = {m_cat.pvalues[term]:.4g})")

header("STEP 7: DIGITAL INTERPERSONAL METRICS (Q15 Comparison, Q17 Validation)")
for v, name in [("comparison", "Social Comparison (Q15)"),
                ("validation", "Validation Seeking (Q17)")]:
    r_att, p_att = stats.spearmanr(df[v], df["attention_difficulty"])
    r_dep, p_dep = stats.spearmanr(df[v], df["depressed"])
    m_v = smf.ols(f"{v} ~ C(relationship) + age + daily_hours + C(gender)", data=df).fit()
    a_v = sm.stats.anova_lm(m_v, typ=2)
    p(f"{name:28s}: r(att)={r_att:.2f} (p={p_att:.3g}), r(dep)={r_dep:.2f} (p={p_dep:.3g}) | "
      f"Relationship ANCOVA F={a_v.loc['C(relationship)', 'F']:.2f}, p={a_v.loc['C(relationship)', 'PR(>F)']:.3f}")

with open(os.path.join(OUT_DIR, "robustness_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(log))
print("\nDone ->", os.path.join(OUT_DIR, "robustness_results.txt"))
