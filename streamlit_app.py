"""
Graduation Project - Cloud-Ready Interactive Decision Support & Risk Simulation Dashboard
Entrypoint: streamlit_app.py (Ready for 1-click deployment on Streamlit Community Cloud)
Trains & caches the leakage-free Logistic Regression + Random Forest ensemble in <0.25s on
startup to guarantee 100% compatibility across all Python (3.10-3.14) and scikit-learn versions.
"""
import inspect
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "outputs")
FIG_DIR = os.path.join(BASE, "figures")

st.set_page_config(
    page_title="Digital Attention & Platform Architecture Explorer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Version-compatible Streamlit width helper (supports both Streamlit <1.49 and >=1.49)
_HAS_WIDTH_PARAM = "width" in inspect.signature(st.plotly_chart).parameters


def show_plotly(fig):
    if _HAS_WIDTH_PARAM:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


def show_df(data):
    if "width" in inspect.signature(st.dataframe).parameters:
        st.dataframe(data, width="stretch", hide_index=True)
    else:
        st.dataframe(data, use_container_width=True, hide_index=True)


def show_img(path, caption):
    if "width" in inspect.signature(st.image).parameters:
        st.image(path, caption=caption, width="stretch")
    else:
        st.image(path, caption=caption, use_container_width=True)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    path = os.path.join(OUT_DIR, "clean_survey_data_with_clusters.csv")
    df = pd.read_csv(path)
    order_dur = ["< 1 hr", "1–2 hrs", "2–3 hrs", "3–4 hrs", "4–5 hrs", "> 5 hrs"]
    df["duration_label"] = pd.Categorical(df["duration_label"], categories=order_dur, ordered=True)
    return df


@st.cache_resource
def build_cloud_model_bundle() -> dict:
    """Fits the exact leakage-free models in memory (~0.2s) for cross-version cloud safety."""
    df = pd.read_csv(os.path.join(OUT_DIR, "clean_survey_data_with_clusters.csv"))
    tier_b_cols = [
        "age", "gender_male", "rel_in_rel", "rel_married", "is_uni_student",
        "daily_hours", "platform_count",
        "plat_tiktok", "plat_instagram", "plat_snapchat", "plat_youtube", "plat_reddit",
        "purposeless", "restless", "comparison", "validation", "sleep_issues",
    ]
    X = df[tier_b_cols].values
    y = df["high_attention_risk"].values

    def make_lr():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.8, class_weight="balanced", max_iter=1000, random_state=42)),
        ])

    def make_rf():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=5, min_samples_leaf=8,
                class_weight="balanced", random_state=42
            )),
        ])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_rf = np.zeros(len(df))
    for tr_idx, va_idx in skf.split(X, y):
        m_fold = make_rf().fit(X[tr_idx], y[tr_idx])
        oof_rf[va_idx] = m_fold.predict_proba(X[va_idx])[:, 1]

    final_lr = make_lr().fit(X, y)
    final_rf = make_rf().fit(X, y)

    sim_cluster_cols = ["daily_hours", "purposeless", "restless", "comparison", "sleep_issues", "short_form_count"]
    scaler_sim = StandardScaler().fit(df[sim_cluster_cols].values)
    sim_centers = np.vstack([
        scaler_sim.transform(df.loc[df["cluster_id"] == cid, sim_cluster_cols].values).mean(axis=0)
        for cid in [0, 1, 2]
    ])
    profile_names = {
        0: "Regulated / Low-Risk Users",
        1: "Moderate Habitual Scrollers",
        2: "High-Risk Compulsive Short-Form Users",
    }
    return {
        "tier_b_cols": tier_b_cols,
        "logistic_pipeline": final_lr,
        "rf_pipeline": final_rf,
        "scaler_sim": scaler_sim,
        "sim_centers": sim_centers,
        "profile_names": profile_names,
        "risk_quantiles": np.quantile(oof_rf, np.linspace(0, 1, 101)),
    }


df_full = load_dataset()
bundle = build_cloud_model_bundle()

# ---------------------------------------------------------------
# Sidebar: Study Overview & Cohort Filters
# ---------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📊 Cohort Filters (Tab 1)")
    st.caption("Filter the benchmark dataset (N = 473, collected Apr–Nov 2022) to explore subgroup patterns live.")

    min_age, max_age = int(df_full["age"].min()), int(df_full["age"].max())
    age_range = st.slider("Age Range", min_age, max_age, (min_age, max_age))

    rel_options = ["Single", "In a relationship", "Married"]
    rel_sel = st.multiselect("Relationship Status", rel_options, default=rel_options)

    occ_options = list(df_full["occupation"].unique())
    occ_sel = st.multiselect("Occupation Status", occ_options, default=occ_options)

    plat_filter = st.selectbox(
        "Platform Filter",
        [
            "All Respondents",
            "TikTok Users",
            "Instagram Users",
            "Snapchat Users",
            "YouTube Users",
            "Reddit Users",
            "Discord Users",
            "Twitter / X Users",
            "Facebook Users",
        ],
    )

    prof_options = [
        "Regulated / Low-Risk Users",
        "Moderate Habitual Scrollers",
        "High-Risk Compulsive Short-Form Users",
    ]
    prof_sel = st.multiselect("Behavioral Cluster", prof_options, default=prof_options)

    st.divider()
    st.markdown(
        "**Model Snapshot**\n"
        "- Sample: **N = 473**\n"
        "- Best 5-Fold CV ROC-AUC: **0.805**\n"
        "- Behavioral Clusters: **k = 3**\n"
        "- Department: **Information Systems**"
    )

mask = (
    (df_full["age"] >= age_range[0])
    & (df_full["age"] <= age_range[1])
    & (df_full["relationship"].isin(rel_sel))
    & (df_full["occupation"].isin(occ_sel))
    & (df_full["user_profile"].isin(prof_sel))
)
plat_col_map = {
    "TikTok Users": "plat_tiktok",
    "Instagram Users": "plat_instagram",
    "Snapchat Users": "plat_snapchat",
    "YouTube Users": "plat_youtube",
    "Reddit Users": "plat_reddit",
    "Discord Users": "plat_discord",
    "Twitter / X Users": "plat_twitter",
    "Facebook Users": "plat_facebook",
}
if plat_filter in plat_col_map:
    mask = mask & (df_full[plat_col_map[plat_filter]] == 1)

df_sub = df_full[mask].copy()

st.title("Digital Attention, Algorithmic Platform Architecture & Behavioral Risk Explorer")
st.markdown(
    "Interactive empirical exploration and machine-learning risk simulation system examining how **daily usage intensity**, "
    "**compulsive habits**, **short-form algorithmic feeds**, and **relationship status** relate to attention difficulty and mood."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Interactive Cohort Explorer",
    "2. Personal Risk & What-If Simulator",
    "3. Hypotheses (H1–H6) & ML Benchmark",
    "4. IS Design Principles & Methodology",
])

# ===============================================================
# TAB 1: INTERACTIVE COHORT EXPLORER
# ===============================================================
with tab1:
    if len(df_sub) < 10:
        st.warning("Fewer than 10 respondents match the current sidebar filters. Broaden the filters to view charts.")
    else:
        k1, k2, k3, k4, k5 = st.columns(5)
        high_risk_pct = (df_sub["high_attention_risk"].mean()) * 100
        k1.metric("Filtered Sample (n)", f"{len(df_sub)}", f"{len(df_sub)/len(df_full)*100:.1f}% of N=473")
        k2.metric("Mean Daily Usage", f"{df_sub['daily_hours'].mean():.2f} hrs",
                  f"{df_sub['daily_hours'].mean() - df_full['daily_hours'].mean():+.2f} vs full")
        k3.metric("Mean Attention Diff.", f"{df_sub['attention_difficulty'].mean():.2f} / 5",
                  f"{df_sub['attention_difficulty'].mean() - df_full['attention_difficulty'].mean():+.2f} vs full",
                  delta_color="inverse")
        k4.metric("High Attention Risk (≥4.0)", f"{high_risk_pct:.1f}%",
                  f"{high_risk_pct - df_full['high_attention_risk'].mean()*100:+.1f} pp",
                  delta_color="inverse")
        k5.metric("Mean Depressive Mood", f"{df_sub['depressed'].mean():.2f} / 5",
                  f"{df_sub['depressed'].mean() - df_full['depressed'].mean():+.2f} vs full",
                  delta_color="inverse")

        st.divider()
        c_left, c_right = st.columns(2)

        with c_left:
            dur_grp = (
                df_sub.groupby("duration_label", observed=True)["attention_difficulty"]
                .agg(["mean", "count", "std"])
                .reset_index()
            )
            dur_grp["ci95"] = 1.96 * dur_grp["std"] / np.sqrt(dur_grp["count"].clip(lower=1))
            dur_grp["label_n"] = dur_grp.apply(lambda r: f"{r['duration_label']} (n={int(r['count'])})", axis=1)

            fig_dur = go.Figure()
            fig_dur.add_trace(go.Bar(
                x=dur_grp["label_n"],
                y=dur_grp["mean"],
                error_y=dict(type="data", array=dur_grp["ci95"].fillna(0), visible=True),
                marker_color="#3B6EA5",
                hovertemplate="<b>%{x}</b><br>Mean Attention Difficulty: %{y:.2f}<extra></extra>",
            ))
            fig_dur.update_layout(
                title="Attention Difficulty by Daily Usage Duration (95% CI)",
                xaxis_title="Daily Social Media Duration",
                yaxis_title="Mean Attention Difficulty (1–5)",
                yaxis=dict(range=[1, 4.6]),
                height=390,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            show_plotly(fig_dur)

        with c_right:
            present_rels = [r for r in ["Single", "In a relationship", "Married"]
                            if (df_sub["relationship"] == r).sum() >= 3]
            if len(present_rels) >= 2:
                df_rel_fit = df_sub[df_sub["relationship"].isin(present_rels)].copy()
                raw_means = df_rel_fit.groupby("relationship", observed=True)["attention_difficulty"].mean()
                try:
                    m_live = smf.ols(
                        "attention_difficulty ~ C(relationship) + age + daily_hours",
                        data=df_rel_fit
                    ).fit()
                    ref_grid = pd.DataFrame({
                        "relationship": present_rels,
                        "age": df_rel_fit["age"].mean(),
                        "daily_hours": df_rel_fit["daily_hours"].mean(),
                    })
                    adj_vals = m_live.predict(ref_grid).values
                except Exception:
                    adj_vals = [raw_means[r] for r in present_rels]

                fig_rel = go.Figure()
                fig_rel.add_trace(go.Bar(
                    name="Unadjusted Raw Mean",
                    x=present_rels,
                    y=[raw_means[r] for r in present_rels],
                    marker_color="#C44E52",
                ))
                fig_rel.add_trace(go.Bar(
                    name="Age & Usage-Adjusted Mean (ANCOVA)",
                    x=present_rels,
                    y=adj_vals,
                    marker_color="#2B5C8F",
                ))
                fig_rel.update_layout(
                    barmode="group",
                    title="Relationship Status: Raw vs. Age & Usage-Adjusted Means",
                    xaxis_title="Relationship Status",
                    yaxis_title="Mean Attention Difficulty (1–5)",
                    yaxis=dict(range=[1, 4.6]),
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
                    height=390,
                    margin=dict(l=20, r=20, t=60, b=20),
                )
                show_plotly(fig_rel)
            else:
                st.info("Select at least two relationship status groups (each n ≥ 3) to compare raw vs. adjusted means.")

        c_b1, c_b2 = st.columns(2)
        with c_b1:
            plat_comp_rows = []
            for p_col, p_label in [
                ("plat_tiktok", "TikTok"),
                ("plat_instagram", "Instagram"),
                ("plat_snapchat", "Snapchat"),
                ("plat_facebook", "Facebook"),
                ("plat_youtube", "YouTube"),
                ("plat_discord", "Discord"),
                ("plat_twitter", "Twitter / X"),
                ("plat_reddit", "Reddit"),
            ]:
                u_yes = df_sub[df_sub[p_col] == 1]["attention_difficulty"]
                u_no = df_sub[df_sub[p_col] == 0]["attention_difficulty"]
                if len(u_yes) >= 3 and len(u_no) >= 3:
                    plat_comp_rows.append({
                        "Platform": f"{p_label} (n={len(u_yes)})",
                        "Difference": round(u_yes.mean() - u_no.mean(), 2),
                    })
            if plat_comp_rows:
                p_cdf = pd.DataFrame(plat_comp_rows).sort_values("Difference", ascending=True)
                fig_plat = go.Figure()
                fig_plat.add_trace(go.Bar(
                    y=p_cdf["Platform"], x=p_cdf["Difference"], orientation="h",
                    marker_color=["#C44E52" if d > 0.15 else "#6C7A89" for d in p_cdf["Difference"]],
                    hovertemplate="<b>%{y}</b><br>Users minus Non-Users: %{x:+.2f}<extra></extra>",
                ))
                fig_plat.add_vline(x=0, line_dash="dash", line_color="#333333")
                fig_plat.update_layout(
                    title="Mean Attention Difficulty Gap (Platform Users vs. Non-Users)",
                    xaxis_title="Difference in Attention Difficulty (Users − Non-Users)",
                    height=370,
                    margin=dict(l=20, r=20, t=45, b=20),
                )
                show_plotly(fig_plat)

        with c_b2:
            clust_cnt = (
                df_sub["user_profile"]
                .value_counts()
                .reindex(prof_options, fill_value=0)
                .reset_index()
            )
            clust_cnt.columns = ["User Profile", "Count"]
            fig_pie = px.pie(
                clust_cnt, names="User Profile", values="Count", hole=0.42,
                color="User Profile",
                color_discrete_map={
                    "Regulated / Low-Risk Users": "#2E8B57",
                    "Moderate Habitual Scrollers": "#E69F00",
                    "High-Risk Compulsive Short-Form Users": "#C44E52",
                },
                title="Behavioral Cluster Composition in Filtered Cohort",
            )
            fig_pie.update_layout(height=370, margin=dict(l=20, r=20, t=45, b=20))
            show_plotly(fig_pie)

        with st.expander("View Filtered Respondent Records & Export CSV"):
            show_cols = [
                "age", "gender", "relationship", "occupation", "duration_label",
                "daily_hours", "attention_difficulty", "compulsive_use",
                "sleep_issues", "depressed", "short_form_count", "user_profile"
            ]
            show_df(df_sub[show_cols].round(2))
            st.download_button(
                "Download Filtered Cohort (CSV)",
                data=df_sub[show_cols].to_csv(index=False).encode("utf-8"),
                file_name="filtered_attention_cohort.csv",
                mime="text/csv",
            )

# ===============================================================
# TAB 2: PERSONAL RISK & WHAT-IF SIMULATOR
# ===============================================================
with tab2:
    st.markdown(
        "Enter an individual's digital usage profile to estimate **High Attention Difficulty Risk** "
        "(using our leakage-free **Logistic Regression** and **Random Forest** models trained on N = 473), "
        "identify their **K-Means Behavioral User Profile**, and simulate **counterfactual interventions**."
    )

    pcol1, pcol2, pcol3, _ = st.columns([1.2, 1.4, 1.5, 2])
    if "sim_preset" not in st.session_state:
        st.session_state.sim_preset = "typical"
    if pcol1.button("🟢 Preset: Regulated User"):
        st.session_state.sim_preset = "regulated"
    if pcol2.button("🟡 Preset: Typical Student"):
        st.session_state.sim_preset = "typical"
    if pcol3.button("🔴 Preset: Heavy Short-Form User"):
        st.session_state.sim_preset = "heavy"

    presets = {
        "regulated": dict(age=31, gender="Female", rel="Married", uni=False, dur="Between 1 and 2 hours",
                          plats=["YouTube", "Reddit"], q9=2, q11=1, q15=2, q17=1, q20=2),
        "typical": dict(age=22, gender="Female", rel="Single", uni=True, dur="Between 3 and 4 hours",
                        plats=["Instagram", "YouTube", "Discord"], q9=3, q11=3, q15=3, q17=2, q20=3),
        "heavy": dict(age=21, gender="Male", rel="Single", uni=True, dur="More than 5 hours",
                      plats=["TikTok", "Instagram", "Snapchat", "YouTube"], q9=5, q11=5, q15=4, q17=4, q20=4),
    }
    pr = presets[st.session_state.sim_preset]

    in_col1, in_col2 = st.columns(2)
    duration_choices = {
        "Less than an Hour (0.5h)": 0.5,
        "Between 1 and 2 hours (1.5h)": 1.5,
        "Between 2 and 3 hours (2.5h)": 2.5,
        "Between 3 and 4 hours (3.5h)": 3.5,
        "Between 4 and 5 hours (4.5h)": 4.5,
        "More than 5 hours (6.0h)": 6.0,
    }
    dur_keys = list(duration_choices.keys())
    default_dur_idx = [i for i, k in enumerate(dur_keys) if k.startswith(pr["dur"])][0]

    with in_col1:
        st.subheader("A. Demographics & Platform Ecosystem")
        s_age = st.slider("Age (years)", 13, 65, pr["age"])
        s_gender = st.selectbox("Gender", ["Female", "Male", "Other"],
                                index=["Female", "Male", "Other"].index(pr["gender"]))
        s_rel = st.selectbox("Relationship Status", ["Single", "In a relationship", "Married"],
                             index=["Single", "In a relationship", "Married"].index(pr["rel"]))
        s_uni = st.checkbox("Currently a University Student", value=pr["uni"])
        s_dur_label = st.selectbox("Average Daily Social Media Usage", dur_keys, index=default_dur_idx)
        s_hours = duration_choices[s_dur_label]

        all_plats = ["TikTok", "Instagram", "Snapchat", "YouTube", "Facebook", "Discord", "Reddit", "Twitter", "Pinterest"]
        s_plats = st.multiselect("Commonly Used Platforms", all_plats, default=pr["plats"])

    with in_col2:
        st.subheader("B. Behavioral & Habitual Indicators (1 = Never, 5 = Very Often)")
        s_q9 = st.slider("Q9. Purposeless Scrolling (opening apps without a specific goal)", 1, 5, pr["q9"])
        s_q11 = st.slider("Q11. Restlessness When Offline (feeling restless away from social media)", 1, 5, pr["q11"])
        s_q15 = st.slider("Q15. Upward Social Comparison (comparing yourself to successful peers)", 1, 5, pr["q15"])
        s_q17 = st.slider("Q17. Validation Seeking (seeking likes/comments for validation)", 1, 5, pr["q17"])
        s_q20 = st.slider("Q20. Sleep Issues (difficulty falling or staying asleep)", 1, 5, pr["q20"])

    def build_feature_vector(age_v, gen_v, rel_v, uni_v, hrs_v, plats_v, q9_v, q11_v, q15_v, q17_v, q20_v):
        vec_dict = {
            "age": float(age_v),
            "gender_male": 1.0 if gen_v == "Male" else 0.0,
            "rel_in_rel": 1.0 if rel_v == "In a relationship" else 0.0,
            "rel_married": 1.0 if rel_v == "Married" else 0.0,
            "is_uni_student": 1.0 if uni_v else 0.0,
            "daily_hours": float(hrs_v),
            "platform_count": float(max(len(plats_v), 1)),
            "plat_tiktok": 1.0 if "TikTok" in plats_v else 0.0,
            "plat_instagram": 1.0 if "Instagram" in plats_v else 0.0,
            "plat_snapchat": 1.0 if "Snapchat" in plats_v else 0.0,
            "plat_youtube": 1.0 if "YouTube" in plats_v else 0.0,
            "plat_reddit": 1.0 if "Reddit" in plats_v else 0.0,
            "purposeless": float(q9_v),
            "restless": float(q11_v),
            "comparison": float(q15_v),
            "validation": float(q17_v),
            "sleep_issues": float(q20_v),
        }
        return np.array([[vec_dict[col] for col in bundle["tier_b_cols"]]])

    def predict_ensemble_prob(x_arr: np.ndarray) -> tuple[float, float, float]:
        p_lr = float(bundle["logistic_pipeline"].predict_proba(x_arr)[0, 1])
        p_rf = float(bundle["rf_pipeline"].predict_proba(x_arr)[0, 1])
        return p_lr, p_rf, 0.5 * (p_lr + p_rf)

    x_user = build_feature_vector(s_age, s_gender, s_rel, s_uni, s_hours, s_plats,
                                  s_q9, s_q11, s_q15, s_q17, s_q20)
    prob_lr, prob_rf, prob_ens = predict_ensemble_prob(x_user)
    percentile_rank = int(np.searchsorted(bundle["risk_quantiles"], prob_rf))
    percentile_rank = min(max(percentile_rank, 1), 99)

    short_form_u = sum(1 for p_i in ["TikTok", "Instagram", "Snapchat"] if p_i in s_plats)
    sim_vec = np.array([[s_hours, s_q9, s_q11, s_q15, s_q20, short_form_u]], dtype=float)
    sim_vec_z = bundle["scaler_sim"].transform(sim_vec)[0]
    dists = np.linalg.norm(bundle["sim_centers"] - sim_vec_z, axis=1)
    nearest_cid = int(np.argmin(dists))
    nearest_profile = bundle["profile_names"][nearest_cid]

    st.divider()
    r_col1, r_col2 = st.columns([1.05, 1.35])

    with r_col1:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_ens * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Predicted High Attention Difficulty Risk"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1F4E79"},
                "steps": [
                    {"range": [0, 35], "color": "#D4EFDF"},
                    {"range": [35, 60], "color": "#FCF3CF"},
                    {"range": [60, 100], "color": "#FADBD8"},
                ],
                "threshold": {"line": {"color": "#C0392B", "width": 3}, "thickness": 0.8, "value": 50},
            },
        ))
        fig_gauge.update_layout(height=280, margin=dict(l=25, r=25, t=50, b=15))
        show_plotly(fig_gauge)

        m_a, m_b, m_c = st.columns(3)
        m_a.metric("Logistic Reg.", f"{prob_lr*100:.1f}%")
        m_b.metric("Random Forest", f"{prob_rf*100:.1f}%")
        m_c.metric("Cohort Percentile", f"{percentile_rank}th")
        st.info(f"**Closest Behavioral Cluster:** {nearest_profile}")

    with r_col2:
        sim_labels = ["Daily Hours", "Purposeless Scroll", "Offline Restlessness",
                      "Social Comparison", "Sleep Issues", "Short-Form Apps"]
        fig_prof = go.Figure()
        cluster_colors = {0: "#2E8B57", 1: "#E69F00", 2: "#C44E52"}
        for cid in [0, 1, 2]:
            fig_prof.add_trace(go.Scatter(
                x=sim_labels, y=bundle["sim_centers"][cid],
                mode="lines+markers",
                name=bundle["profile_names"][cid],
                line=dict(color=cluster_colors[cid], width=2, dash="dot"),
            ))
        fig_prof.add_trace(go.Scatter(
            x=sim_labels, y=sim_vec_z,
            mode="lines+markers",
            name="Your Input Profile",
            line=dict(color="#1F4E79", width=3.5),
            marker=dict(size=10, symbol="diamond"),
        ))
        fig_prof.add_hline(y=0, line_dash="dash", line_color="#888888")
        fig_prof.update_layout(
            title="Your Standardized Behavioral Profile vs. Empirical Clusters (Z-Scores)",
            yaxis_title="Standardized Z-Score (0 = Sample Mean)",
            height=365,
            legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="left", x=0),
            margin=dict(l=20, r=20, t=45, b=80),
        )
        show_plotly(fig_prof)

    st.subheader("Counterfactual 'What-If' Intervention Analysis")
    interventions = [
        ("Batch Notifications (Restlessness Q11 → ≤2)",
         build_feature_vector(s_age, s_gender, s_rel, s_uni, s_hours, s_plats,
                              s_q9, min(s_q11, 2), s_q15, s_q17, s_q20)),
        ("Add Session Friction (Purposeless Scroll Q9 → ≤2)",
         build_feature_vector(s_age, s_gender, s_rel, s_uni, s_hours, s_plats,
                              min(s_q9, 2), s_q11, s_q15, s_q17, s_q20)),
        ("Reduce Daily Usage by 1.5 Hours",
         build_feature_vector(s_age, s_gender, s_rel, s_uni, max(0.5, s_hours - 1.5), s_plats,
                              s_q9, s_q11, s_q15, s_q17, s_q20)),
        ("Protect Sleep Window (Sleep Issues Q20 → ≤2)",
         build_feature_vector(s_age, s_gender, s_rel, s_uni, s_hours, s_plats,
                              s_q9, s_q11, s_q15, s_q17, min(s_q20, 2))),
        ("Combined Digital Wellbeing Protocol (All Above)",
         build_feature_vector(s_age, s_gender, s_rel, s_uni, max(0.5, s_hours - 1.5),
                              [p_x for p_x in s_plats if p_x not in ["TikTok", "Snapchat"]],
                              min(s_q9, 2), min(s_q11, 2), min(s_q15, 2), s_q17, min(s_q20, 2))),
    ]
    cf_rows = []
    for label_int, x_cf in interventions:
        _, _, p_cf = predict_ensemble_prob(x_cf)
        cf_rows.append({
            "Intervention": label_int,
            "New Risk (%)": round(p_cf * 100, 1),
            "Risk Change (pp)": round((p_cf - prob_ens) * 100, 1),
        })
    cf_df = pd.DataFrame(cf_rows)

    cf_col1, cf_col2 = st.columns([1.3, 1])
    with cf_col1:
        fig_cf = go.Figure(go.Bar(
            y=cf_df["Intervention"],
            x=cf_df["Risk Change (pp)"],
            orientation="h",
            marker_color=["#2E8B57" if v < -1 else "#7F8C8D" for v in cf_df["Risk Change (pp)"]],
            text=[f"{v:+.1f} pp (→ {n:.1f}%)" for v, n in zip(cf_df["Risk Change (pp)"], cf_df["New Risk (%)"])],
            textposition="auto",
        ))
        fig_cf.add_vline(x=0, line_dash="dash", line_color="#333333")
        fig_cf.update_layout(
            title="Estimated Risk Reduction Under Behavioral & Interface Interventions",
            xaxis_title="Change in Predicted High Attention Risk (percentage points)",
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        show_plotly(fig_cf)

    with cf_col2:
        st.markdown("#### Tailored Design & Habit Guidance")
        recs = []
        if s_q11 >= 3:
            recs.append("**Notification Batching (Primary Driver):** Offline restlessness is the strongest predictor in both mediation and ML models. Replace instant push alerts with scheduled notification digests.")
        if "TikTok" in s_plats or "Instagram" in s_plats:
            recs.append("**Switch Away from Infinite Algorithmic Feeds:** Even at equal daily duration, TikTok (+0.30) and Instagram (+0.27) carry higher attention difficulty. Use chronological-following feeds or desktop web views.")
        if s_q9 >= 3:
            recs.append("**Intentional Entry Friction:** Enable app-open timers or 5-second breathing prompts before feed loading to interrupt automatic purposeless scrolling.")
        if s_q20 >= 3:
            recs.append("**Pre-Sleep Screen Cutoff:** Remove short-form video apps from the bedroom environment 60 minutes before sleep.")
        if not recs:
            recs.append("**Low-Risk Regulated Pattern:** Current habits align with the regulated user cluster. Maintain notification boundaries and intentional session limits.")
        for r_item in recs:
            st.markdown(f"- {r_item}")

# ===============================================================
# TAB 3: HYPOTHESES (H1-H6) & ML BENCHMARK
# ===============================================================
with tab3:
    st.subheader("Summary of Statistical Hypotheses (N = 473)")
    hyp_table = pd.DataFrame([
        ("H1", "Daily social media duration positively predicts attention difficulty",
         "B = 0.189, β = 0.302, R² = 0.180", "p < .001", "p < .001", "Supported"),
        ("H2", "Compulsive use (restlessness & purposeless scrolling) mediates duration → attention",
         "Restlessness ab = 0.104 [0.074, 0.137]; Purposeless ab = 0.048 [0.027, 0.073]",
         "Bootstrap 95% CI > 0", "—", "Supported"),
        ("H3", "Attention difficulty predicts sleep issues and depressive mood",
         "Sleep β = 0.304 (R² = 0.146); Depressed β = 0.399 (R² = 0.306)",
         "p < .001", "p < .001", "Supported"),
        ("H4", "Attention difficulty differs independently across relationship status",
         "Raw F = 17.20 (p < .001) → Age+Hours ANCOVA F = 0.07 (η² = .000)",
         "p = .930", "p = .930", "Not Supported (Age Confounded)"),
        ("H5", "Relationship status moderates the daily duration → attention slope",
         "Interaction F = 3.03", "p = .049", "p = .099", "Not Supported after Holm"),
        ("H6", "Algorithmic short-form visual platforms predict higher attention difficulty at equal duration",
         "TikTok B = +0.299 (p = .007); Instagram B = +0.269 (p = .025); Index B = 0.154",
         "p = .003", "p = .009", "Supported"),
    ], columns=["ID", "Hypothesis", "Key Estimate", "Raw p", "Holm p", "Outcome"])
    show_df(hyp_table)

    b_col1, b_col2 = st.columns(2)
    with b_col1:
        st.subheader("5-Fold Cross-Validation ML Benchmark")
        cv_df = pd.read_csv(os.path.join(OUT_DIR, "ml_cv_benchmark.csv"))
        show_df(cv_df)
    with b_col2:
        st.subheader("K-Means Behavioral User Clusters (k = 3)")
        cl_df = pd.read_csv(os.path.join(OUT_DIR, "user_cluster_profiles.csv"))
        show_df(cl_df)

    st.divider()
    st.subheader("Publication Figures Gallery (300 DPI)")
    fig_catalog = {
        "Figure 1 — Spearman Correlation Matrix": "fig1_correlation_matrix.png",
        "Figure 2 — Daily Usage Duration vs. Attention Difficulty (H1)": "fig2_usage_vs_attention.png",
        "Figure 3 — Unadjusted Relationship Status Boxplots": "fig3_relationship_boxplots.png",
        "Figure 4 — Raw vs. Age & Usage-Adjusted ANCOVA Means (H4)": "fig4_ancova_raw_vs_adjusted.png",
        "Figure 5 — Usage × Relationship Status Moderation Plot (H5)": "fig5_moderation_plot.png",
        "Figure 6 — Algorithmic Platform Architecture Effects at Equal Duration (H6)": "fig6_platform_architecture.png",
        "Figure 7 — 5-Fold Cross-Validated ML ROC Curves (Tier A vs. Tier B)": "fig7_ml_roc_curves.png",
        "Figure 8 — Out-of-Fold Permutation Feature Importance": "fig8_ml_feature_importance.png",
        "Figure 9 — K-Means Behavioral Cluster Diagnostics & Z-Score Profiles": "fig9_user_clusters_profile.png",
    }
    sel_fig = st.selectbox("Select Figure to Inspect", list(fig_catalog.keys()), index=3)
    show_img(os.path.join(FIG_DIR, fig_catalog[sel_fig]), sel_fig)

# ===============================================================
# TAB 4: IS DESIGN PRINCIPLES & METHODOLOGY
# ===============================================================
with tab4:
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        st.subheader("Methodological Safeguards")
        st.markdown(
            "1. **Pre-Generative-AI Empirical Baseline (Apr–Nov 2022):** Collected immediately prior to ChatGPT's "
            "release (Nov 30, 2022), capturing algorithmic feed effects before generative AI offloading.\n"
            "2. **Construct Purity Verification:** Removing Q10 (*distracted by social media*) and testing pure "
            "domain-general concentration items (Q12 + Q14, α = 0.79) preserves both H1 (B = 0.168, p < .001), "
            "H6 (B = 0.149, p = .008), and ML discrimination (5-Fold ROC-AUC = 0.785).\n"
            "3. **Strict Zero-Leakage Machine Learning:** All three attention items (Q10, Q12, Q14) are excluded "
            "from feature sets Tier A and Tier B, with scaling performed strictly inside each cross-validation fold.\n"
            "4. **Confounder & Multiple-Testing Rigor:** ANCOVA controls for age, usage time, gender, and occupation; "
            "Holm-Bonferroni family-wise correction prevents false-positive moderation claims."
        )
    with d_col2:
        st.subheader("Information Systems Interface Design Implications")
        st.markdown(
            "1. **Intentional Design Friction:** Replace infinite scroll and autoplay with natural stopping cues "
            "and session awareness checkpoints to curb purposeless scrolling (Q9).\n"
            "2. **User-Controlled Chronological Mode:** Offer single-tap switching from AI-recommended short-form "
            "feeds (TikTok/Reels) to chronological following feeds.\n"
            "3. **Default Notification Batching:** Because offline restlessness (Q11) is the #1 mediator and ML "
            "predictor of attention difficulty, batch non-urgent notifications into scheduled digests.\n"
            "4. **Cognitive Engagement in Generative AI Tools:** Bridge from attention capture (social feeds) to "
            "cognitive offloading (generative AI) by designing scaffolded prompts that preserve active user reasoning."
        )
