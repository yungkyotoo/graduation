"""
Graduation Project - Machine Learning & Behavioral User Clustering (03_ml_and_clustering.py)
Purpose:
  1. Predict High Attention Difficulty Risk (score >= 4.0 on 1-5 scale; 35.3% prevalence)
     strictly WITHOUT data leakage (zero attention items in X), comparing:
       - Feature Tier A: Passive/Observable Digital Footprint (demographics, hours, platforms)
       - Feature Tier B: Full Behavioral Profile (+ purposeless scrolling, restlessness,
         social comparison, validation seeking, sleep issues)
     across Logistic Regression, Random Forest, and Gradient Boosting (Stratified 5-Fold CV).
  2. Compute cross-validated Permutation Feature Importance (Explainable AI).
  3. Segment users into interpretable behavioral profiles via K-Means clustering (k=2..6
     evaluated via Silhouette & Elbow; 3-profile behavioral typology profiled across demographics
     and platform architecture).
  4. Export trained model bundle (./models/attention_risk_bundle.joblib) for the live
     Interactive Web Dashboard.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    balanced_accuracy_score, roc_curve
)
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font="Segoe UI")

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE)
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
FIG_DIR = os.path.join(ROOT_DIR, "figures")
MOD_DIR = os.path.join(ROOT_DIR, "models")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MOD_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(OUT_DIR, "clean_survey_data.csv"))

log = []


def p(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    log.append(s)


def header(title):
    p("\n" + "=" * 76)
    p(title)
    p("=" * 76)


# ---------------------------------------------------------------
# 1) Feature Engineering (Strictly Leakage-Free)
# ---------------------------------------------------------------
df["gender_male"] = (df["gender"] == "Male").astype(int)
df["rel_in_rel"] = (df["relationship"] == "In a relationship").astype(int)
df["rel_married"] = (df["relationship"] == "Married").astype(int)
df["is_uni_student"] = (df["occupation"] == "University Student").astype(int)

# Binary classification targets (never used as predictors!)
df["high_attention_risk"] = (df["attention_difficulty"] >= 4.0).astype(int)
df["high_pure_att_risk"] = (df["attention_pure"] >= 4.0).astype(int)

tier_a_cols = [
    "age", "gender_male", "rel_in_rel", "rel_married", "is_uni_student",
    "daily_hours", "platform_count",
    "plat_tiktok", "plat_instagram", "plat_snapchat", "plat_youtube", "plat_reddit"
]
tier_b_cols = tier_a_cols + [
    "purposeless", "restless", "comparison", "validation", "sleep_issues"
]

feature_labels = {
    "age": "Age (years)",
    "gender_male": "Gender: Male",
    "rel_in_rel": "Status: In a Relationship",
    "rel_married": "Status: Married",
    "is_uni_student": "Occupation: University Student",
    "daily_hours": "Daily Usage Duration (hrs)",
    "platform_count": "Total Platforms Used",
    "plat_tiktok": "Uses TikTok",
    "plat_instagram": "Uses Instagram",
    "plat_snapchat": "Uses Snapchat",
    "plat_youtube": "Uses YouTube",
    "plat_reddit": "Uses Reddit",
    "purposeless": "Purposeless Scrolling (Q9)",
    "restless": "Restlessness Offline (Q11)",
    "comparison": "Social Comparison (Q15)",
    "validation": "Validation Seeking (Q17)",
    "sleep_issues": "Sleep Issues (Q20)",
}

header("1. TARGET VARIABLE & FEATURE TIER SUMMARY")
pos_n = int(df["high_attention_risk"].sum())
p(f"Sample size: N = {len(df)}")
p(f"Primary Target (Attention Difficulty >= 4.0): {pos_n} / {len(df)} ({pos_n / len(df) * 100:.1f}% positive)")
p(f"Tier A (Observable Usage & Demographics): {len(tier_a_cols)} features")
p(f"Tier B (+ Behavioral & Habitual Indicators): {len(tier_b_cols)} features")
p("Note: All three attention items (Q10, Q12, Q14) are completely excluded from predictors.")

# ---------------------------------------------------------------
# 2) Stratified 5-Fold Cross-Validation Benchmark
# ---------------------------------------------------------------
header("2. STRATIFIED 5-FOLD CROSS-VALIDATION BENCHMARK")


def make_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.8, class_weight="balanced", max_iter=1000, random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=5, min_samples_leaf=8,
                class_weight="balanced", random_state=42
            ))
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=100, max_depth=2, learning_rate=0.05,
                subsample=0.8, random_state=42
            ))
        ]),
    }


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y = df["high_attention_risk"].values

cv_records = []
oof_probs = {}

for tier_name, cols in [("Tier A (Observable Only)", tier_a_cols),
                        ("Tier B (Full Behavioral)", tier_b_cols)]:
    X = df[cols].values
    models = make_models()
    p(f"\n--- {tier_name} ---")
    for m_name, pipe in models.items():
        fold_aucs, fold_aps, fold_f1s, fold_baccs = [], [], [], []
        oof_p = np.zeros(len(df))
        for tr_idx, va_idx in skf.split(X, y):
            pipe.fit(X[tr_idx], y[tr_idx])
            prob = pipe.predict_proba(X[va_idx])[:, 1]
            oof_p[va_idx] = prob
            pred = (prob >= 0.5).astype(int)
            fold_aucs.append(roc_auc_score(y[va_idx], prob))
            fold_aps.append(average_precision_score(y[va_idx], prob))
            fold_f1s.append(f1_score(y[va_idx], pred))
            fold_baccs.append(balanced_accuracy_score(y[va_idx], pred))
        oof_probs[(tier_name, m_name)] = oof_p
        rec = {
            "Tier": tier_name,
            "Model": m_name,
            "ROC_AUC_mean": round(float(np.mean(fold_aucs)), 3),
            "ROC_AUC_sd": round(float(np.std(fold_aucs)), 3),
            "PR_AUC_mean": round(float(np.mean(fold_aps)), 3),
            "F1_mean": round(float(np.mean(fold_f1s)), 3),
            "Bal_Acc_mean": round(float(np.mean(fold_baccs)), 3),
        }
        cv_records.append(rec)
        p(f"  {m_name:22s}: ROC-AUC = {rec['ROC_AUC_mean']:.3f} (±{rec['ROC_AUC_sd']:.3f}) | "
          f"PR-AUC = {rec['PR_AUC_mean']:.3f} | F1 = {rec['F1_mean']:.3f} | Bal.Acc = {rec['Bal_Acc_mean']:.3f}")

cv_df = pd.DataFrame(cv_records)
cv_df.to_csv(os.path.join(OUT_DIR, "ml_cv_benchmark.csv"), index=False)

# Sensitivity check on Pure Domain-General Attention (Q12 + Q14 >= 4.0)
y_pure = df["high_pure_att_risk"].values
X_b = df[tier_b_cols].values
pure_aucs = []
pipe_pure = make_models()["Logistic Regression"]
for tr_idx, va_idx in skf.split(X_b, y_pure):
    pipe_pure.fit(X_b[tr_idx], y_pure[tr_idx])
    pure_aucs.append(roc_auc_score(y_pure[va_idx], pipe_pure.predict_proba(X_b[va_idx])[:, 1]))
p(f"\nSensitivity Check (Target = Pure Attention Q12+Q14 >= 4.0, Logistic Regression Tier B): "
  f"5-Fold ROC-AUC = {np.mean(pure_aucs):.3f} (±{np.std(pure_aucs):.3f})")

# Plot ROC Curves (Tier A vs Tier B)
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
palette_m = {
    "Logistic Regression": "#2B5C8F",
    "Random Forest": "#55A868",
    "Gradient Boosting": "#C44E52",
}
for idx_t, tier_name in enumerate(["Tier A (Observable Only)", "Tier B (Full Behavioral)"]):
    ax[idx_t].plot([0, 1], [0, 1], "--", color="#888888", linewidth=1, label="Random Chance (AUC = 0.50)")
    for m_name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
        probs = oof_probs[(tier_name, m_name)]
        fpr, tpr, _ = roc_curve(y, probs)
        auc_val = roc_auc_score(y, probs)
        ax[idx_t].plot(fpr, tpr, linewidth=2.2, color=palette_m[m_name],
                       label=f"{m_name} (AUC = {auc_val:.3f})")
    ax[idx_t].set_xlabel("False Positive Rate (1 − Specificity)")
    if idx_t == 0:
        ax[idx_t].set_ylabel("True Positive Rate (Sensitivity)")
    ax[idx_t].set_title(f"{'A) ' if idx_t == 0 else 'B) '}{tier_name}")
    ax[idx_t].legend(loc="lower right", fontsize=9, frameon=True)
plt.suptitle("5-Fold Cross-Validated ROC Curves for High Attention Difficulty Risk (N = 473)", fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig7_ml_roc_curves.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 3) Explainable AI: Cross-Validated Permutation Feature Importance
# ---------------------------------------------------------------
header("3. EXPLAINABLE AI - OUT-OF-FOLD PERMUTATION FEATURE IMPORTANCE")
# Use Random Forest & Logistic Regression out-of-fold permutation importance on Tier B
imp_matrix_rf = []
imp_matrix_lr = []
for tr_idx, va_idx in skf.split(X_b, y):
    rf_pipe = make_models()["Random Forest"].fit(X_b[tr_idx], y[tr_idx])
    lr_pipe = make_models()["Logistic Regression"].fit(X_b[tr_idx], y[tr_idx])
    perm_rf = permutation_importance(
        rf_pipe, X_b[va_idx], y[va_idx], scoring="roc_auc", n_repeats=30, random_state=42
    )
    perm_lr = permutation_importance(
        lr_pipe, X_b[va_idx], y[va_idx], scoring="roc_auc", n_repeats=30, random_state=42
    )
    imp_matrix_rf.append(perm_rf.importances_mean)
    imp_matrix_lr.append(perm_lr.importances_mean)

imp_rf_mean = np.mean(imp_matrix_rf, axis=0)
imp_rf_sd = np.std(imp_matrix_rf, axis=0)
imp_lr_mean = np.mean(imp_matrix_lr, axis=0)
imp_lr_sd = np.std(imp_matrix_lr, axis=0)

imp_df = pd.DataFrame({
    "feature": tier_b_cols,
    "label": [feature_labels[col] for col in tier_b_cols],
    "LR_AUC_drop_mean": imp_lr_mean.round(4),
    "LR_AUC_drop_sd": imp_lr_sd.round(4),
    "RF_AUC_drop_mean": imp_rf_mean.round(4),
    "RF_AUC_drop_sd": imp_rf_sd.round(4),
}).sort_values("RF_AUC_drop_mean", ascending=False)
imp_df.to_csv(os.path.join(OUT_DIR, "ml_feature_importance.csv"), index=False)
p(imp_df[["label", "LR_AUC_drop_mean", "RF_AUC_drop_mean"]].to_string(index=False))

top_imp = imp_df.head(10).sort_values("RF_AUC_drop_mean", ascending=True)
fig, ax = plt.subplots(figsize=(8.4, 5.0))
y_pos = np.arange(len(top_imp))
ax.barh(y_pos - 0.18, top_imp["RF_AUC_drop_mean"], height=0.35,
        xerr=top_imp["RF_AUC_drop_sd"] / np.sqrt(5), capsize=3,
        color="#55A868", label="Random Forest")
ax.barh(y_pos + 0.18, top_imp["LR_AUC_drop_mean"], height=0.35,
        xerr=top_imp["LR_AUC_drop_sd"] / np.sqrt(5), capsize=3,
        color="#2B5C8F", label="Logistic Regression")
ax.axvline(0, color="#333333", linestyle="--", linewidth=0.9)
ax.set_yticks(y_pos)
ax.set_yticklabels(top_imp["label"])
ax.set_xlabel("Mean Decrease in Validation ROC-AUC When Feature Is Permuted (± SE)")
ax.set_title("Top 10 Predictors of High Attention Risk (Permutation Importance)", fontsize=11.5)
ax.legend(loc="lower right", frameon=True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig8_ml_feature_importance.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 4) Behavioral User Profiling via K-Means Clustering
# ---------------------------------------------------------------
header("4. K-MEANS BEHAVIORAL USER PROFILING")
cluster_features = [
    "daily_hours", "purposeless", "restless", "attention_difficulty",
    "comparison", "depressed", "sleep_issues", "short_form_count"
]
cluster_labels_map = {
    "daily_hours": "Daily Hours",
    "purposeless": "Purposeless Scroll",
    "restless": "Restlessness",
    "attention_difficulty": "Attention Diff.",
    "comparison": "Social Comparison",
    "depressed": "Depressive Mood",
    "sleep_issues": "Sleep Issues",
    "short_form_count": "Short-Form Apps",
}

scaler_clust = StandardScaler()
X_clust = scaler_clust.fit_transform(df[cluster_features].values)

ks = list(range(2, 7))
inertias, silhouettes = [], []
for k in ks:
    km_temp = KMeans(n_clusters=k, random_state=42, n_init=25).fit(X_clust)
    inertias.append(km_temp.inertia_)
    sil = silhouette_score(X_clust, km_temp.labels_)
    silhouettes.append(sil)
    p(f"  k = {k}: Silhouette = {sil:.3f} | Inertia = {km_temp.inertia_:.1f}")

# Fit 3-tier behavioral typology and order clusters from lowest to highest attention difficulty
km3 = KMeans(n_clusters=3, random_state=42, n_init=30).fit(X_clust)
raw_labels = km3.labels_
order_by_att = np.argsort(
    [df.loc[raw_labels == c_i, "attention_difficulty"].mean() for c_i in range(3)]
)
remap = {int(old_c): int(new_c) for new_c, old_c in enumerate(order_by_att)}
df["cluster_id"] = [remap[c_i] for c_i in raw_labels]

profile_names = {
    0: "Regulated / Low-Risk Users",
    1: "Moderate Habitual Scrollers",
    2: "High-Risk Compulsive Short-Form Users",
}
df["user_profile"] = df["cluster_id"].map(profile_names)

# Reorder KMeans cluster_centers_ to match 0, 1, 2 order for inference in dashboard
ordered_centers = km3.cluster_centers_[order_by_att]

prof_summary = df.groupby(["cluster_id", "user_profile"])[
    cluster_features + ["age", "plat_tiktok", "plat_instagram"]
].mean().round(2)
prof_counts = df["user_profile"].value_counts()
p("\nCluster Sizes:")
for cid in [0, 1, 2]:
    pname = profile_names[cid]
    cnt = int((df["cluster_id"] == cid).sum())
    p(f"  Cluster {cid} - {pname}: n = {cnt} ({cnt / len(df) * 100:.1f}%)")

p("\nCluster Means Across Behavioral & Demographic Dimensions:")
p(prof_summary.to_string())
prof_summary.to_csv(os.path.join(OUT_DIR, "user_cluster_profiles.csv"))

# Kruskal-Wallis across clusters
for col_check in ["daily_hours", "attention_difficulty", "age", "short_form_count"]:
    grps = [df.loc[df["cluster_id"] == i, col_check].values for i in [0, 1, 2]]
    kw_h, kw_p = stats.kruskal(*grps)
    p(f"  Cluster separation on {col_check:20s}: Kruskal-Wallis H = {kw_h:.2f}, p = {kw_p:.4g}")

# Two-panel figure: A) Silhouette/Inertia diagnostics, B) Standardized Z-Score Profile Plot
fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1, 1.8]})

ax_twin = ax[0].twinx()
l1 = ax[0].plot(ks, silhouettes, "o-", color="#2B5C8F", linewidth=2, markersize=7, label="Silhouette Score")
l2 = ax_twin.plot(ks, inertias, "s--", color="#C44E52", linewidth=1.8, markersize=6, label="Within-Cluster Inertia")
ax[0].axvline(3, color="#55A868", linestyle=":", linewidth=1.6, label="Selected Typology (k = 3)")
ax[0].set_xlabel("Number of Clusters (k)")
ax[0].set_ylabel("Silhouette Score", color="#2B5C8F")
ax_twin.set_ylabel("Inertia (SSE)", color="#C44E52")
ax[0].set_xticks(ks)
ax[0].set_title("A) Cluster Selection Diagnostics")
lines_all = l1 + l2
labels_all = [l.get_label() for l in lines_all]
ax[0].legend(lines_all, labels_all, loc="upper right", fontsize=8.5, frameon=True)
ax_twin.grid(False)

x_feat = np.arange(len(cluster_features))
colors_c = ["#2E8B57", "#E69F00", "#C44E52"]
markers_c = ["o", "s", "^"]
ax[1].axhline(0, color="#555555", linestyle="--", linewidth=1)
for cid in [0, 1, 2]:
    cnt = int((df["cluster_id"] == cid).sum())
    ax[1].plot(
        x_feat, ordered_centers[cid],
        marker=markers_c[cid], linewidth=2.3, markersize=7, color=colors_c[cid],
        label=f"{profile_names[cid]} (n={cnt})"
    )
ax[1].set_xticks(x_feat)
ax[1].set_xticklabels([cluster_labels_map[f] for f in cluster_features], rotation=25, ha="right")
ax[1].set_ylabel("Standardized Mean (Z-Score)")
ax[1].set_ylim(-1.75, 1.15)
ax[1].set_title("B) Standardized Behavioral Profiles Across User Clusters (N = 473)")
ax[1].legend(loc="lower right", fontsize=8.8, frameon=True)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig9_user_clusters_profile.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 5) Export Final Trained Model Bundle for Live Web Dashboard
# ---------------------------------------------------------------
# Fit final probability-calibrated Logistic Regression & Random Forest on full N=473
final_lr = make_models()["Logistic Regression"].fit(df[tier_b_cols].values, y)
final_rf = make_models()["Random Forest"].fit(df[tier_b_cols].values, y)

# Also fit clustering on non-attention behavioral inputs for user self-assessment assignment
sim_cluster_cols = ["daily_hours", "purposeless", "restless", "comparison", "sleep_issues", "short_form_count"]
scaler_sim = StandardScaler().fit(df[sim_cluster_cols].values)
sim_centers = np.vstack([
    scaler_sim.transform(df.loc[df["cluster_id"] == cid, sim_cluster_cols].values).mean(axis=0)
    for cid in [0, 1, 2]
])

bundle = {
    "tier_b_cols": tier_b_cols,
    "feature_labels": feature_labels,
    "logistic_pipeline": final_lr,
    "rf_pipeline": final_rf,
    "sim_cluster_cols": sim_cluster_cols,
    "scaler_sim": scaler_sim,
    "sim_centers": sim_centers,
    "profile_names": profile_names,
    "risk_quantiles": np.quantile(oof_probs[("Tier B (Full Behavioral)", "Random Forest")], np.linspace(0, 1, 101)),
    "cv_summary": cv_records,
}
joblib.dump(bundle, os.path.join(MOD_DIR, "attention_risk_bundle.joblib"))
df.to_csv(os.path.join(OUT_DIR, "clean_survey_data_with_clusters.csv"), index=False)

with open(os.path.join(OUT_DIR, "ml_and_clustering_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(log))
print("\nDone. Saved ML results, figures, and model bundle to:", MOD_DIR)
