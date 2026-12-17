"""
Generates a 100% standalone, zero-dependency, offline-capable HTML Decision-Support Dashboard
(offline_dashboard.html) containing:
  - Embedded N=473 cleaned survey dataset
  - Exact trained Logistic Regression weights, StandardScaler parameters, risk quantiles,
    and K-Means behavioral cluster centroids
  - Pure Vanilla JS + crisp SVG interactive charts (zero CDN or internet required!)
  - 3 Tabs:
      1. Interactive Cohort Explorer (with real-time OLS ANCOVA in JS!)
      2. Personal Attention Risk & Counterfactual What-If Simulator
      3. Empirical Hypotheses (H1-H6), ML Benchmark & IS Design Principles
"""
import json
import os
import joblib
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DF_PATH = os.path.join(BASE, "outputs", "clean_survey_data_with_clusters.csv")
MOD_PATH = os.path.join(BASE, "models", "attention_risk_bundle.joblib")
HTML_OUT = os.path.join(BASE, "offline_dashboard.html")

df = pd.read_csv(DF_PATH)
bundle = joblib.load(MOD_PATH)

# Extract compact records for N=473
records = []
for _, r in df.iterrows():
    records.append({
        "age": int(round(r["age"])),
        "gen": str(r["gender"]),
        "rel": str(r["relationship"]),
        "occ": str(r["occupation"]),
        "dur": str(r["duration_label"]),
        "hrs": round(float(r["daily_hours"]), 1),
        "att": round(float(r["attention_difficulty"]), 3),
        "comp": round(float(r["compulsive_use"]), 2),
        "slp": int(round(r["sleep_issues"])),
        "dep": int(round(r["depressed"])),
        "risk": int(r["high_attention_risk"]),
        "prof": str(r["user_profile"]),
        "tiktok": int(r["plat_tiktok"]),
        "ig": int(r["plat_instagram"]),
        "snap": int(r["plat_snapchat"]),
        "fb": int(r["plat_facebook"]),
        "yt": int(r["plat_youtube"]),
        "disc": int(r["plat_discord"]),
        "tw": int(r["plat_twitter"]),
        "red": int(r["plat_reddit"]),
    })

lr_pipe = bundle["logistic_pipeline"]
lr_scaler = lr_pipe.named_steps["scaler"]
lr_clf = lr_pipe.named_steps["clf"]

# Compute Logistic Regression quantiles on N=473 for exact offline percentile matching
X_b = df[bundle["tier_b_cols"]].values
lr_probs_all = lr_pipe.predict_proba(X_b)[:, 1]
lr_quantiles = np.quantile(lr_probs_all, np.linspace(0, 1, 101)).round(4).tolist()

model_payload = {
    "tier_b_cols": bundle["tier_b_cols"],
    "lr_mean": lr_scaler.mean_.round(6).tolist(),
    "lr_scale": lr_scaler.scale_.round(6).tolist(),
    "lr_coef": lr_clf.coef_[0].round(6).tolist(),
    "lr_intercept": round(float(lr_clf.intercept_[0]), 6),
    "lr_quantiles": lr_quantiles,
    "sim_mean": bundle["scaler_sim"].mean_.round(6).tolist(),
    "sim_scale": bundle["scaler_sim"].scale_.round(6).tolist(),
    "sim_centers": bundle["sim_centers"].round(4).tolist(),
    "profile_names": [bundle["profile_names"][0], bundle["profile_names"][1], bundle["profile_names"][2]],
}

html_template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Digital Attention & Platform Architecture Explorer (Offline Edition)</title>
<style>
  :root {
    --navy-dark: #0D1F3C;
    --navy: #1A365D;
    --navy-mid: #2B4C7E;
    --bg: #F6F8FB;
    --card: #FFFFFF;
    --border: #D6DFEC;
    --text: #161B22;
    --muted: #526075;
    --green: #1E6B43;
    --amber: #C97A00;
    --red: #B83236;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: Georgia, "Times New Roman", serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    background: linear-gradient(90deg, var(--navy-dark), var(--navy));
    color: #fff;
    padding: 18px 28px;
    border-bottom: 3px solid var(--navy-mid);
  }
  header h1 { font-size: 1.38rem; font-weight: bold; letter-spacing: 0.2px; }
  header p { font-size: 0.88rem; color: #D2E0F5; margin-top: 4px; font-style: italic; }
  .badge-offline {
    display: inline-block;
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 0.75rem;
    font-style: normal;
    margin-left: 10px;
    vertical-align: middle;
  }
  .tabs {
    display: flex;
    gap: 4px;
    background: #E7EEF7;
    padding: 10px 28px 0 28px;
    border-bottom: 1px solid var(--border);
  }
  .tab-btn {
    font-family: Georgia, serif;
    font-size: 0.94rem;
    padding: 9px 18px;
    border: 1px solid transparent;
    border-bottom: none;
    border-radius: 6px 6px 0 0;
    background: transparent;
    color: var(--muted);
    cursor: pointer;
    font-weight: bold;
  }
  .tab-btn.active {
    background: var(--bg);
    color: var(--navy);
    border-color: var(--border);
  }
  .container { max-width: 1360px; margin: 0 auto; padding: 20px 28px 36px 28px; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .grid-sidebar { display: grid; grid-template-columns: 280px 1fr; gap: 20px; align-items: start; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 16px; }
  .kpi-row { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 15px 17px;
    box-shadow: 0 1px 3px rgba(13,31,60,0.04);
  }
  .card h3 {
    font-size: 0.98rem;
    color: var(--navy);
    border-bottom: 1px solid #E8EEF5;
    padding-bottom: 7px;
    margin-bottom: 11px;
  }
  .kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi-val { font-size: 1.45rem; font-weight: bold; color: var(--navy); margin-top: 4px; }
  .kpi-sub { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
  label.ctrl { display: block; font-size: 0.84rem; font-weight: bold; margin: 10px 0 4px 0; color: var(--navy); }
  select, input[type="range"] { width: 100%; font-family: Georgia, serif; font-size: 0.86rem; }
  select { padding: 5px 7px; border: 1px solid var(--border); border-radius: 4px; background: #fff; }
  .chk-group { display: flex; flex-wrap: wrap; gap: 6px 11px; font-size: 0.83rem; margin-top: 4px; }
  .chk-group label { display: flex; align-items: center; gap: 4px; cursor: pointer; }
  .preset-bar { display: flex; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; }
  .btn {
    font-family: Georgia, serif;
    font-size: 0.85rem;
    padding: 7px 14px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: #fff;
    cursor: pointer;
    font-weight: bold;
    color: var(--navy);
  }
  .btn:hover { background: #EDF2FA; }
  .booktabs { width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 6px; }
  .booktabs thead tr { border-top: 2px solid var(--navy); border-bottom: 1.5px solid var(--navy); background: #F1F5FA; }
  .booktabs tbody tr:last-child { border-bottom: 2px solid var(--navy); }
  .booktabs th, .booktabs td { padding: 7px 9px; text-align: left; }
  .booktabs tbody tr:nth-child(even) { background: #FAFBFD; }
  .rec-list { padding-left: 18px; font-size: 0.88rem; }
  .rec-list li { margin-bottom: 8px; }
  .pill { display: inline-block; padding: 3px 9px; border-radius: 4px; font-size: 0.82rem; font-weight: bold; }
  .pill-low { background: #D4EFDF; color: #196F3D; }
  .pill-mod { background: #FCF3CF; color: #9A6700; }
  .pill-high { background: #FADBD8; color: #922B21; }
  svg { width: 100%; height: auto; display: block; }
  @media (max-width: 980px) {
    .grid-sidebar, .grid-2, .kpi-row { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<header>
  <h1>Digital Attention, Algorithmic Platform Architecture &amp; Behavioral Risk Explorer
    <span class="badge-offline">100% Offline Standalone Artifact</span>
  </h1>
  <p>Department of Information Systems Graduation Project — Empirical Cohort Explorer &amp; ML Counterfactual Simulator (N = 473)</p>
</header>

<div class="tabs">
  <button class="tab-btn active" onclick="switchTab(0)">1. Interactive Cohort Explorer</button>
  <button class="tab-btn" onclick="switchTab(1)">2. Personal Risk &amp; What-If Simulator</button>
  <button class="tab-btn" onclick="switchTab(2)">3. Hypotheses (H1–H6), ML Benchmark &amp; IS Design</button>
</div>

<div class="container">
  <!-- TAB 1 -->
  <div class="tab-panel active" id="tab-0">
    <div class="grid-sidebar">
      <div class="card">
        <h3>Cohort Filters (N = 473)</h3>
        <label class="ctrl">Min Age: <span id="lbl-min-age">13</span> yrs</label>
        <input type="range" id="f-min-age" min="13" max="65" value="13" oninput="updateExplorer()">
        <label class="ctrl">Max Age: <span id="lbl-max-age">65</span> yrs</label>
        <input type="range" id="f-max-age" min="13" max="65" value="65" oninput="updateExplorer()">

        <label class="ctrl">Relationship Status</label>
        <div class="chk-group">
          <label><input type="checkbox" class="f-rel" value="Single" checked onchange="updateExplorer()"> Single</label>
          <label><input type="checkbox" class="f-rel" value="In a relationship" checked onchange="updateExplorer()"> Partnered</label>
          <label><input type="checkbox" class="f-rel" value="Married" checked onchange="updateExplorer()"> Married</label>
        </div>

        <label class="ctrl">Occupation Filter</label>
        <select id="f-occ" onchange="updateExplorer()">
          <option value="ALL">All Occupations</option>
          <option value="University Student">University Students Only (n=290)</option>
          <option value="Salaried Worker">Salaried Workers (n=126)</option>
          <option value="School Student">School Students (n=49)</option>
        </select>

        <label class="ctrl">Platform Filter</label>
        <select id="f-plat" onchange="updateExplorer()">
          <option value="ALL">All Respondents</option>
          <option value="tiktok">TikTok Users</option>
          <option value="ig">Instagram Users</option>
          <option value="snap">Snapchat Users</option>
          <option value="yt">YouTube Users</option>
          <option value="red">Reddit Users</option>
          <option value="disc">Discord Users</option>
        </select>

        <label class="ctrl">Behavioral Cluster</label>
        <select id="f-prof" onchange="updateExplorer()">
          <option value="ALL">All Clusters</option>
          <option value="Regulated / Low-Risk Users">0. Regulated / Low-Risk</option>
          <option value="Moderate Habitual Scrollers">1. Moderate Habitual</option>
          <option value="High-Risk Compulsive Short-Form Users">2. High-Risk Compulsive</option>
        </select>

        <button class="btn" style="width:100%; margin-top:14px;" onclick="resetFilters()">Reset Filters</button>
      </div>

      <div>
        <div class="kpi-row">
          <div class="card"><div class="kpi-label">Filtered Sample</div><div class="kpi-val" id="k-n">473</div><div class="kpi-sub" id="k-n-sub">100.0% of N=473</div></div>
          <div class="card"><div class="kpi-label">Mean Daily Usage</div><div class="kpi-val" id="k-hrs">3.55 h</div><div class="kpi-sub">Category midpoint</div></div>
          <div class="card"><div class="kpi-label">Mean Attention Diff.</div><div class="kpi-val" id="k-att">3.31</div><div class="kpi-sub">Scale: 1.0 to 5.0</div></div>
          <div class="card"><div class="kpi-label">High Risk (≥ 4.0)</div><div class="kpi-val" id="k-risk">35.3%</div><div class="kpi-sub">Frequent difficulty</div></div>
          <div class="card"><div class="kpi-label">Depressive Mood</div><div class="kpi-val" id="k-dep">3.26</div><div class="kpi-sub">Scale: 1.0 to 5.0</div></div>
        </div>

        <div class="grid-2">
          <div class="card">
            <h3>H1: Attention Difficulty by Daily Usage (95% CI)</h3>
            <div id="chart-dur"></div>
          </div>
          <div class="card">
            <h3>H4: Raw vs. Age &amp; Usage-Adjusted Means (Live OLS)</h3>
            <div id="chart-rel"></div>
          </div>
        </div>

        <div class="grid-2">
          <div class="card">
            <h3>H6: Attention Gap (Platform Users minus Non-Users)</h3>
            <div id="chart-plat"></div>
          </div>
          <div class="card">
            <h3>Behavioral User Cluster Composition</h3>
            <div id="chart-clust"></div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2 -->
  <div class="tab-panel" id="tab-1">
    <div class="preset-bar">
      <button class="btn" onclick="applyPreset('reg')">🟢 Preset 1: Regulated User</button>
      <button class="btn" onclick="applyPreset('typ')">🟡 Preset 2: Typical University Student</button>
      <button class="btn" onclick="applyPreset('hvy')">🔴 Preset 3: Heavy Short-Form User</button>
    </div>

    <div class="grid-2" style="margin-top:0;">
      <div class="card">
        <h3>A. Demographics &amp; Platform Ecosystem</h3>
        <label class="ctrl">Age: <span id="s-age-lbl">22</span> years</label>
        <input type="range" id="s-age" min="13" max="65" value="22" oninput="runSim()">

        <div class="grid-2" style="margin-top:6px;">
          <div>
            <label class="ctrl">Gender</label>
            <select id="s-gen" onchange="runSim()">
              <option value="Female">Female</option>
              <option value="Male">Male</option>
              <option value="Other">Other</option>
            </select>
          </div>
          <div>
            <label class="ctrl">Relationship Status</label>
            <select id="s-rel" onchange="runSim()">
              <option value="Single">Single</option>
              <option value="In a relationship">In a relationship</option>
              <option value="Married">Married</option>
            </select>
          </div>
        </div>

        <label class="ctrl">Daily Social Media Duration</label>
        <select id="s-hrs" onchange="runSim()">
          <option value="0.5">Less than an Hour (0.5 h)</option>
          <option value="1.5">Between 1 and 2 hours (1.5 h)</option>
          <option value="2.5">Between 2 and 3 hours (2.5 h)</option>
          <option value="3.5" selected>Between 3 and 4 hours (3.5 h)</option>
          <option value="4.5">Between 4 and 5 hours (4.5 h)</option>
          <option value="6.0">More than 5 hours (6.0 h)</option>
        </select>

        <div class="chk-group" style="margin-top:10px;">
          <label><input type="checkbox" id="s-uni" checked onchange="runSim()"> <b>University Student</b></label>
        </div>

        <label class="ctrl">Active Platforms Used</label>
        <div class="chk-group">
          <label><input type="checkbox" class="s-pl" value="TikTok" onchange="runSim()"> TikTok</label>
          <label><input type="checkbox" class="s-pl" value="Instagram" checked onchange="runSim()"> Instagram</label>
          <label><input type="checkbox" class="s-pl" value="Snapchat" onchange="runSim()"> Snapchat</label>
          <label><input type="checkbox" class="s-pl" value="YouTube" checked onchange="runSim()"> YouTube</label>
          <label><input type="checkbox" class="s-pl" value="Facebook" onchange="runSim()"> Facebook</label>
          <label><input type="checkbox" class="s-pl" value="Discord" checked onchange="runSim()"> Discord</label>
          <label><input type="checkbox" class="s-pl" value="Reddit" onchange="runSim()"> Reddit</label>
          <label><input type="checkbox" class="s-pl" value="Twitter" onchange="runSim()"> Twitter/X</label>
        </div>
      </div>

      <div class="card">
        <h3>B. Behavioral &amp; Habitual Indicators (1 = Never, 5 = Very Often)</h3>
        <label class="ctrl">Q9. Purposeless Scrolling: <span id="s-q9-lbl">3</span> / 5</label>
        <input type="range" id="s-q9" min="1" max="5" value="3" oninput="runSim()">

        <label class="ctrl">Q11. Restlessness When Offline: <span id="s-q11-lbl">3</span> / 5</label>
        <input type="range" id="s-q11" min="1" max="5" value="3" oninput="runSim()">

        <label class="ctrl">Q15. Upward Social Comparison: <span id="s-q15-lbl">3</span> / 5</label>
        <input type="range" id="s-q15" min="1" max="5" value="3" oninput="runSim()">

        <label class="ctrl">Q17. Social Validation Seeking: <span id="s-q17-lbl">2</span> / 5</label>
        <input type="range" id="s-q17" min="1" max="5" value="2" oninput="runSim()">

        <label class="ctrl">Q20. Sleep Issues: <span id="s-q20-lbl">3</span> / 5</label>
        <input type="range" id="s-q20" min="1" max="5" value="3" oninput="runSim()">
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>Predicted High Attention Difficulty Risk (Leakage-Free Model)</h3>
        <div id="chart-gauge"></div>
        <div style="display:flex; justify-content:space-between; align-items:center; margin-top:10px; font-size:0.9rem;">
          <div><b>Cohort Percentile:</b> <span id="sim-pct">50th</span> percentile</div>
          <div><b>Nearest Cluster:</b> <span id="sim-clust" class="pill pill-mod">Moderate Habitual</span></div>
        </div>
      </div>
      <div class="card">
        <h3>Your Standardized Z-Score Profile vs. Empirical Clusters</h3>
        <div id="chart-zprof"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>Counterfactual "What-If" Intervention Simulator</h3>
        <div id="chart-whatif"></div>
      </div>
      <div class="card">
        <h3>Tailored Interface &amp; Digital Wellbeing Recommendations</h3>
        <ul class="rec-list" id="sim-recs"></ul>
      </div>
    </div>
  </div>

  <!-- TAB 3 -->
  <div class="tab-panel" id="tab-2">
    <div class="card">
      <h3>Summary of Econometric Hypotheses (N = 473, Apr–Nov 2022 Baseline)</h3>
      <table class="booktabs">
        <thead>
          <tr><th>ID</th><th>Hypothesis</th><th>Key Estimate</th><th>Raw p</th><th>Holm p</th><th>Decision</th></tr>
        </thead>
        <tbody>
          <tr><td><b>H1</b></td><td>Daily usage duration positively predicts attention difficulty</td><td>B = 0.189, β = 0.302, R² = 0.180</td><td>&lt; .001</td><td>&lt; .001</td><td>Supported</td></tr>
          <tr><td><b>H2</b></td><td>Offline restlessness &amp; purposeless scrolling mediate duration → attention</td><td>Restless ab = 0.104; Purposeless ab = 0.048</td><td>95% CI &gt; 0</td><td>—</td><td>Supported</td></tr>
          <tr><td><b>H3</b></td><td>Attention difficulty predicts sleep issues and depressive mood</td><td>Sleep β = 0.304; Depressed β = 0.399</td><td>&lt; .001</td><td>&lt; .001</td><td>Supported</td></tr>
          <tr><td><b>H4</b></td><td>Attention difficulty differs independently by relationship status</td><td>Raw F = 17.20 → ANCOVA F = 0.07 (η² = .000)</td><td>.930</td><td>.930</td><td>Age-Confounded</td></tr>
          <tr><td><b>H5</b></td><td>Relationship status moderates the duration → attention slope</td><td>Interaction F = 3.03</td><td>.049</td><td>.099</td><td>Rejected (Holm)</td></tr>
          <tr><td><b>H6</b></td><td>Short-form visual feeds predict higher attention difficulty at equal hours</td><td>TikTok B = +0.299; Instagram B = +0.269</td><td>.003</td><td>.009</td><td>Supported</td></tr>
        </tbody>
      </table>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>5-Fold Cross-Validation ML Benchmark (Target: Attention ≥ 4.0)</h3>
        <table class="booktabs">
          <thead><tr><th>Feature Tier</th><th>Classifier</th><th>ROC-AUC</th><th>F1</th><th>Bal. Acc</th></tr></thead>
          <tbody>
            <tr><td>Tier A (Observable)</td><td>Logistic Regression</td><td>0.667 ± .044</td><td>0.543</td><td>62.2%</td></tr>
            <tr><td>Tier A (Observable)</td><td>Random Forest</td><td>0.658 ± .026</td><td>0.536</td><td>59.9%</td></tr>
            <tr><td><b>Tier B (+ Behavioral)</b></td><td><b>Logistic Regression</b></td><td><b>0.805 ± .032</b></td><td><b>0.668</b></td><td><b>74.0%</b></td></tr>
            <tr><td><b>Tier B (+ Behavioral)</b></td><td><b>Random Forest</b></td><td><b>0.793 ± .032</b></td><td><b>0.675</b></td><td><b>74.5%</b></td></tr>
            <tr><td>Tier B (+ Behavioral)</td><td>Gradient Boosting</td><td>0.788 ± .040</td><td>0.587</td><td>68.7%</td></tr>
          </tbody>
        </table>
      </div>

      <div class="card">
        <h3>Actionable Information Systems Design Principles</h3>
        <ul class="rec-list">
          <li><b>1. Default Notification Batching:</b> Offline restlessness (Q11) is the #1 mediator and ML predictor. Replace variable push alerts with scheduled digests.</li>
          <li><b>2. Intentional Stopping Cues:</b> Insert 15-minute session recap boundaries to interrupt automatic purposeless scrolling (Q9).</li>
          <li><b>3. One-Tap Chronological Feed Mode:</b> Allow users to opt out of algorithmic short-form video injection on multimodal platforms.</li>
          <li><b>4. Scaffolded Generative AI Interfaces:</b> Preserve active user synthesis against passive cognitive offloading.</li>
        </ul>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;
const MODEL = __MODEL_JSON__;

function switchTab(idx) {
  document.querySelectorAll('.tab-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
  document.querySelectorAll('.tab-panel').forEach((p, i) => p.classList.toggle('active', i === idx));
}

function mean(arr) { return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0; }
function sd(arr) {
  if (arr.length < 2) return 0;
  const m = mean(arr);
  return Math.sqrt(arr.reduce((s, x) => s + (x - m) * (x - m), 0) / (arr.length - 1));
}

// Minimal Gaussian elimination for live 5x5 OLS ANCOVA in browser
function solveLinear(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let i = 0; i < n; i++) {
    let maxR = i;
    for (let k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[maxR][i])) maxR = k;
    [M[i], M[maxR]] = [M[maxR], M[i]];
    if (Math.abs(M[i][i]) < 1e-9) return null;
    for (let k = i + 1; k < n; k++) {
      const c = M[k][i] / M[i][i];
      for (let j = i; j <= n; j++) M[k][j] -= c * M[i][j];
    }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = M[i][n];
    for (let j = i + 1; j < n; j++) s -= M[i][j] * x[j];
    x[i] = s / M[i][i];
  }
  return x;
}

function olsAdjustedMeans(rows, groups) {
  // Design: y = b0 + sum_{g=1..G-1} b_g * I(rel==groups[g]) + b_age * age + b_hrs * hrs
  const k = 1 + (groups.length - 1) + 2;
  const XtX = Array.from({length: k}, () => new Array(k).fill(0));
  const Xty = new Array(k).fill(0);
  for (const r of rows) {
    const x = [1];
    for (let g = 1; g < groups.length; g++) x.push(r.rel === groups[g] ? 1 : 0);
    x.push(r.age, r.hrs);
    for (let i = 0; i < k; i++) {
      Xty[i] += x[i] * r.att;
      for (let j = 0; j < k; j++) XtX[i][j] += x[i] * x[j];
    }
  }
  const beta = solveLinear(XtX, Xty);
  if (!beta) return groups.map(g => mean(rows.filter(r => r.rel === g).map(r => r.att)));
  const mAge = mean(rows.map(r => r.age));
  const mHrs = mean(rows.map(r => r.hrs));
  return groups.map((g, idx) => {
    let pred = beta[0] + beta[k - 2] * mAge + beta[k - 1] * mHrs;
    if (idx > 0) pred += beta[idx];
    return pred;
  });
}

function resetFilters() {
  document.getElementById('f-min-age').value = 13;
  document.getElementById('f-max-age').value = 65;
  document.querySelectorAll('.f-rel').forEach(c => c.checked = true);
  document.getElementById('f-occ').value = 'ALL';
  document.getElementById('f-plat').value = 'ALL';
  document.getElementById('f-prof').value = 'ALL';
  updateExplorer();
}

function updateExplorer() {
  let minA = parseInt(document.getElementById('f-min-age').value);
  let maxA = parseInt(document.getElementById('f-max-age').value);
  if (minA > maxA) { const t = minA; minA = maxA; maxA = t; }
  document.getElementById('lbl-min-age').textContent = minA;
  document.getElementById('lbl-max-age').textContent = maxA;

  const rels = Array.from(document.querySelectorAll('.f-rel:checked')).map(c => c.value);
  const occ = document.getElementById('f-occ').value;
  const plat = document.getElementById('f-plat').value;
  const prof = document.getElementById('f-prof').value;

  const sub = DATA.filter(r =>
    r.age >= minA && r.age <= maxA &&
    rels.includes(r.rel) &&
    (occ === 'ALL' || r.occ === occ) &&
    (plat === 'ALL' || r[plat] === 1) &&
    (prof === 'ALL' || r.prof === prof)
  );

  document.getElementById('k-n').textContent = sub.length;
  document.getElementById('k-n-sub').textContent = (sub.length / DATA.length * 100).toFixed(1) + '% of N=473';
  if (sub.length < 5) {
    document.getElementById('chart-dur').innerHTML = '<p style="color:#8B1E24;padding:20px;">Fewer than 5 records match current filters.</p>';
    return;
  }
  document.getElementById('k-hrs').textContent = mean(sub.map(r => r.hrs)).toFixed(2) + ' h';
  document.getElementById('k-att').textContent = mean(sub.map(r => r.att)).toFixed(2);
  document.getElementById('k-risk').textContent = (mean(sub.map(r => r.risk)) * 100).toFixed(1) + '%';
  document.getElementById('k-dep').textContent = mean(sub.map(r => r.dep)).toFixed(2);

  renderDurationChart(sub);
  renderRelChart(sub);
  renderPlatChart(sub);
  renderClustChart(sub);
}

function renderDurationChart(sub) {
  const cats = ["< 1 hr", "1–2 hrs", "2–3 hrs", "3–4 hrs", "4–5 hrs", "> 5 hrs"];
  const W = 500, H = 250, padL = 46, padR = 16, padT = 18, padB = 48;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const yToPx = y => padT + plotH * (1 - (y - 1.0) / 3.6);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let yv = 1; yv <= 4.5; yv += 0.5) {
    const py = yToPx(yv);
    svg += `<line x1="${padL}" y1="${py}" x2="${W-padR}" y2="${py}" stroke="#E6ECF5" stroke-width="1"/>`;
    if (yv % 1 === 0) svg += `<text x="${padL-7}" y="${py+4}" text-anchor="end" font-size="10.5" fill="#526075">${yv.toFixed(1)}</text>`;
  }
  const bw = plotW / cats.length;
  cats.forEach((c, i) => {
    const vals = sub.filter(r => r.dur === c).map(r => r.att);
    const cx = padL + i * bw + bw / 2;
    if (vals.length > 0) {
      const m = mean(vals);
      const ci = vals.length > 1 ? 1.96 * sd(vals) / Math.sqrt(vals.length) : 0;
      const topY = yToPx(m), botY = yToPx(1.0);
      svg += `<rect x="${cx - bw*0.32}" y="${topY}" width="${bw*0.64}" height="${Math.max(0, botY - topY)}" fill="#3B6EA5" rx="2"/>`;
      if (ci > 0) {
        const yHi = yToPx(Math.min(4.6, m + ci)), yLo = yToPx(Math.max(1.0, m - ci));
        svg += `<line x1="${cx}" y1="${yHi}" x2="${cx}" y2="${yLo}" stroke="#14181F" stroke-width="1.6"/>`;
        svg += `<line x1="${cx-5}" y1="${yHi}" x2="${cx+5}" y2="${yHi}" stroke="#14181F" stroke-width="1.6"/>`;
        svg += `<line x1="${cx-5}" y1="${yLo}" x2="${cx+5}" y2="${yLo}" stroke="#14181F" stroke-width="1.6"/>`;
      }
      svg += `<text x="${cx}" y="${topY-6}" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#1A365D">${m.toFixed(2)}</text>`;
    }
    svg += `<text x="${cx}" y="${H-26}" text-anchor="middle" font-size="10" fill="#161B22">${c}</text>`;
    svg += `<text x="${cx}" y="${H-12}" text-anchor="middle" font-size="9" fill="#526075">(n=${vals.length})</text>`;
  });
  svg += `</svg>`;
  document.getElementById('chart-dur').innerHTML = svg;
}

function renderRelChart(sub) {
  const allG = ["Single", "In a relationship", "Married"];
  const groups = allG.filter(g => sub.filter(r => r.rel === g).length >= 3);
  if (groups.length < 2) {
    document.getElementById('chart-rel').innerHTML = '<p style="color:#526075;padding:18px;font-size:0.88rem;">Select at least 2 relationship status groups (n ≥ 3 each) to compare raw vs. ANCOVA adjusted means.</p>';
    return;
  }
  const subFit = sub.filter(r => groups.includes(r.rel));
  const rawM = groups.map(g => mean(subFit.filter(r => r.rel === g).map(r => r.att)));
  const adjM = olsAdjustedMeans(subFit, groups);

  const W = 500, H = 250, padL = 44, padR = 16, padT = 28, padB = 38;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const yToPx = y => padT + plotH * (1 - (y - 1.0) / 3.6);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  // Legend
  svg += `<rect x="${padL}" y="4" width="11" height="11" fill="#C44E52"/><text x="${padL+15}" y="13" font-size="10" fill="#161B22">Unadjusted Raw Mean</text>`;
  svg += `<rect x="${padL+155}" y="4" width="11" height="11" fill="#1A365D"/><text x="${padL+170}" y="13" font-size="10" fill="#161B22">Age &amp; Duration Adjusted (ANCOVA)</text>`;

  for (let yv = 1; yv <= 4.5; yv += 0.5) {
    const py = yToPx(yv);
    svg += `<line x1="${padL}" y1="${py}" x2="${W-padR}" y2="${py}" stroke="#E6ECF5" stroke-width="1"/>`;
    if (yv % 1 === 0) svg += `<text x="${padL-7}" y="${py+4}" text-anchor="end" font-size="10.5" fill="#526075">${yv.toFixed(1)}</text>`;
  }
  const gw = plotW / groups.length;
  groups.forEach((g, i) => {
    const cx = padL + i * gw + gw / 2;
    const y1 = yToPx(rawM[i]), y2 = yToPx(adjM[i]), y0 = yToPx(1.0);
    svg += `<rect x="${cx - 32}" y="${y1}" width="28" height="${Math.max(0, y0-y1)}" fill="#C44E52" rx="2"/>`;
    svg += `<text x="${cx - 18}" y="${y1-4}" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#8B1E24">${rawM[i].toFixed(2)}</text>`;
    svg += `<rect x="${cx + 4}" y="${y2}" width="28" height="${Math.max(0, y0-y2)}" fill="#1A365D" rx="2"/>`;
    svg += `<text x="${cx + 18}" y="${y2-4}" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#1A365D">${adjM[i].toFixed(2)}</text>`;
    svg += `<text x="${cx}" y="${H-14}" text-anchor="middle" font-size="10.5" fill="#161B22">${g}</text>`;
  });
  svg += `</svg>`;
  document.getElementById('chart-rel').innerHTML = svg;
}

function renderPlatChart(sub) {
  const pList = [
    ["tiktok", "TikTok"], ["ig", "Instagram"], ["snap", "Snapchat"], ["fb", "Facebook"],
    ["yt", "YouTube"], ["disc", "Discord"], ["tw", "Twitter/X"], ["red", "Reddit"]
  ];
  const diffs = [];
  for (const [k, lbl] of pList) {
    const yes = sub.filter(r => r[k] === 1).map(r => r.att);
    const no = sub.filter(r => r[k] === 0).map(r => r.att);
    if (yes.length >= 3 && no.length >= 3) {
      diffs.push({lbl: `${lbl} (n=${yes.length})`, d: mean(yes) - mean(no)});
    }
  }
  diffs.sort((a, b) => b.d - a.d);
  const W = 500, H = 235, padL = 128, padR = 45, padT = 12, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xToPx = x => padL + ((x + 0.5) / 1.3) * plotW;
  const zeroX = xToPx(0);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  svg += `<line x1="${zeroX}" y1="${padT}" x2="${zeroX}" y2="${H-padB}" stroke="#333" stroke-dasharray="4,3"/>`;
  const rh = plotH / Math.max(diffs.length, 1);
  diffs.forEach((item, i) => {
    const cy = padT + i * rh + rh / 2;
    const px = xToPx(Math.max(-0.48, Math.min(0.78, item.d)));
    const xStart = Math.min(zeroX, px), bw = Math.abs(px - zeroX);
    const clr = item.d > 0.15 ? "#C44E52" : "#6C7A89";
    svg += `<rect x="${xStart}" y="${cy - rh*0.32}" width="${bw}" height="${rh*0.64}" fill="${clr}" rx="2"/>`;
    svg += `<text x="${padL-7}" y="${cy+4}" text-anchor="end" font-size="10" fill="#161B22">${item.lbl}</text>`;
    svg += `<text x="${item.d >= 0 ? px+5 : px-5}" y="${cy+4}" text-anchor="${item.d >= 0 ? 'start' : 'end'}" font-size="9.5" font-weight="bold" fill="${clr}">${item.d >= 0 ? '+' : ''}${item.d.toFixed(2)}</text>`;
  });
  svg += `<text x="${zeroX}" y="${H-6}" text-anchor="middle" font-size="9.5" fill="#526075">0.00 (Users − Non-Users)</text>`;
  svg += `</svg>`;
  document.getElementById('chart-plat').innerHTML = svg;
}

function renderClustChart(sub) {
  const names = [
    ["Regulated / Low-Risk Users", "#2E8B57"],
    ["Moderate Habitual Scrollers", "#E69F00"],
    ["High-Risk Compulsive Short-Form Users", "#C44E52"]
  ];
  const W = 500, H = 235;
  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  names.forEach(([nm, clr], i) => {
    const cnt = sub.filter(r => r.prof === nm).length;
    const pct = sub.length ? (cnt / sub.length * 100) : 0;
    const y = 26 + i * 66;
    svg += `<text x="16" y="${y}" font-size="11" font-weight="bold" fill="#161B22">${nm}</text>`;
    svg += `<text x="${W-16}" y="${y}" text-anchor="end" font-size="11" font-weight="bold" fill="${clr}">${cnt} (${pct.toFixed(1)}%)</text>`;
    svg += `<rect x="16" y="${y+8}" width="${W-32}" height="20" fill="#EAEFF7" rx="4"/>`;
    svg += `<rect x="16" y="${y+8}" width="${(W-32)*(pct/100)}" height="20" fill="${clr}" rx="4"/>`;
  });
  svg += `</svg>`;
  document.getElementById('chart-clust').innerHTML = svg;
}

// ---------------- TAB 2: SIMULATOR ----------------
function applyPreset(code) {
  const presets = {
    reg: {age:31, gen:'Female', rel:'Married', hrs:'1.5', uni:false, pl:['YouTube','Reddit'], q9:2, q11:1, q15:2, q17:1, q20:2},
    typ: {age:22, gen:'Female', rel:'Single', hrs:'3.5', uni:true, pl:['Instagram','YouTube','Discord'], q9:3, q11:3, q15:3, q17:2, q20:3},
    hvy: {age:21, gen:'Male', rel:'Single', hrs:'6.0', uni:true, pl:['TikTok','Instagram','Snapchat','YouTube'], q9:5, q11:5, q15:4, q17:4, q20:4}
  }[code];
  document.getElementById('s-age').value = presets.age;
  document.getElementById('s-gen').value = presets.gen;
  document.getElementById('s-rel').value = presets.rel;
  document.getElementById('s-hrs').value = presets.hrs;
  document.getElementById('s-uni').checked = presets.uni;
  document.querySelectorAll('.s-pl').forEach(c => c.checked = presets.pl.includes(c.value));
  document.getElementById('s-q9').value = presets.q9;
  document.getElementById('s-q11').value = presets.q11;
  document.getElementById('s-q15').value = presets.q15;
  document.getElementById('s-q17').value = presets.q17;
  document.getElementById('s-q20').value = presets.q20;
  runSim();
}

function predictLR(inp) {
  const vec = [
    inp.age,
    inp.gen === 'Male' ? 1 : 0,
    inp.rel === 'In a relationship' ? 1 : 0,
    inp.rel === 'Married' ? 1 : 0,
    inp.uni ? 1 : 0,
    inp.hrs,
    Math.max(inp.plats.length, 1),
    inp.plats.includes('TikTok') ? 1 : 0,
    inp.plats.includes('Instagram') ? 1 : 0,
    inp.plats.includes('Snapchat') ? 1 : 0,
    inp.plats.includes('YouTube') ? 1 : 0,
    inp.plats.includes('Reddit') ? 1 : 0,
    inp.q9, inp.q11, inp.q15, inp.q17, inp.q20
  ];
  let logit = MODEL.lr_intercept;
  for (let i = 0; i < vec.length; i++) {
    const z = (vec[i] - MODEL.lr_mean[i]) / MODEL.lr_scale[i];
    logit += z * MODEL.lr_coef[i];
  }
  return 1.0 / (1.0 + Math.exp(-logit));
}

function runSim() {
  const inp = {
    age: parseFloat(document.getElementById('s-age').value),
    gen: document.getElementById('s-gen').value,
    rel: document.getElementById('s-rel').value,
    hrs: parseFloat(document.getElementById('s-hrs').value),
    uni: document.getElementById('s-uni').checked,
    plats: Array.from(document.querySelectorAll('.s-pl:checked')).map(c => c.value),
    q9: parseFloat(document.getElementById('s-q9').value),
    q11: parseFloat(document.getElementById('s-q11').value),
    q15: parseFloat(document.getElementById('s-q15').value),
    q17: parseFloat(document.getElementById('s-q17').value),
    q20: parseFloat(document.getElementById('s-q20').value),
  };
  document.getElementById('s-age-lbl').textContent = inp.age;
  ['q9','q11','q15','q17','q20'].forEach(k => document.getElementById('s-'+k+'-lbl').textContent = inp[k]);

  const prob = predictLR(inp);
  let pct = MODEL.lr_quantiles.findIndex(q => q >= prob);
  if (pct < 0) pct = 99;
  pct = Math.max(1, Math.min(99, pct));
  document.getElementById('sim-pct').textContent = pct + 'th';

  // Gauge SVG
  const p100 = prob * 100;
  const barClr = p100 < 35 ? '#1E6B43' : (p100 < 60 ? '#C97A00' : '#B83236');
  let gSvg = `<svg viewBox="0 0 460 110">
    <rect x="15" y="42" width="150.5" height="24" fill="#D4EFDF" rx="3"/>
    <rect x="165.5" y="42" width="107.5" height="24" fill="#FCF3CF"/>
    <rect x="273" y="42" width="172" height="24" fill="#FADBD8" rx="3"/>
    <rect x="15" y="47" width="${4.3 * p100}" height="14" fill="#1A365D" rx="3"/>
    <line x1="${15 + 4.3*50}" y1="36" x2="${15 + 4.3*50}" y2="72" stroke="#8B1E24" stroke-width="2" stroke-dasharray="3,2"/>
    <text x="230" y="28" text-anchor="middle" font-size="22" font-weight="bold" fill="${barClr}">${p100.toFixed(1)}% Predicted Risk</text>
    <text x="15" y="88" font-size="10" fill="#526075">0% (Low)</text>
    <text x="230" y="88" text-anchor="middle" font-size="10" fill="#8B1E24">50% Threshold</text>
    <text x="445" y="88" text-anchor="end" font-size="10" fill="#526075">100% (High)</text>
  </svg>`;
  document.getElementById('chart-gauge').innerHTML = gSvg;

  // Z-score profile & nearest cluster
  const sf = ['TikTok','Instagram','Snapchat'].filter(p => inp.plats.includes(p)).length;
  const rawSim = [inp.hrs, inp.q9, inp.q11, inp.q15, inp.q20, sf];
  const zSim = rawSim.map((v, i) => (v - MODEL.sim_mean[i]) / MODEL.sim_scale[i]);
  let bestC = 0, bestD = 1e9;
  MODEL.sim_centers.forEach((ctr, cid) => {
    const d = Math.sqrt(ctr.reduce((s, v, i) => s + (v - zSim[i])*(v - zSim[i]), 0));
    if (d < bestD) { bestD = d; bestC = cid; }
  });
  const clSpan = document.getElementById('sim-clust');
  clSpan.textContent = MODEL.profile_names[bestC];
  clSpan.className = 'pill ' + ['pill-low','pill-mod','pill-high'][bestC];

  // Profile overlay SVG
  const zLabels = ["Daily Hrs", "Purposeless", "Restlessness", "Comparison", "Sleep", "Short-Form"];
  const W = 500, H = 215, padL = 42, padR = 18, padT = 26, padB = 34;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const zToY = z => padT + plotH * (1 - (Math.max(-1.8, Math.min(1.6, z)) + 1.8) / 3.4);
  const iToX = i => padL + (i / (zLabels.length - 1)) * plotW;
  let pSvg = `<svg viewBox="0 0 ${W} ${H}">`;
  pSvg += `<line x1="${padL}" y1="${zToY(0)}" x2="${W-padR}" y2="${zToY(0)}" stroke="#888" stroke-dasharray="4,3"/>`;
  const cClrs = ["#2E8B57", "#E69F00", "#C44E52"];
  MODEL.sim_centers.forEach((ctr, cid) => {
    const pts = ctr.map((v, i) => `${iToX(i)},${zToY(v)}`).join(' ');
    pSvg += `<polyline fill="none" stroke="${cClrs[cid]}" stroke-width="1.6" stroke-dasharray="3,3" points="${pts}"/>`;
  });
  const uPts = zSim.map((v, i) => `${iToX(i)},${zToY(v)}`).join(' ');
  pSvg += `<polyline fill="none" stroke="#1A365D" stroke-width="3" points="${uPts}"/>`;
  zSim.forEach((v, i) => {
    pSvg += `<circle cx="${iToX(i)}" cy="${zToY(v)}" r="4.5" fill="#1A365D"/>`;
    pSvg += `<text x="${iToX(i)}" y="${H-10}" text-anchor="middle" font-size="9.5" fill="#161B22">${zLabels[i]}</text>`;
  });
  pSvg += `<text x="${padL}" y="14" font-size="9.5" font-weight="bold" fill="#1A365D">Solid Navy: Your Profile   |   Dashed Green / Amber / Red: Clusters 0, 1, 2</text>`;
  pSvg += `</svg>`;
  document.getElementById('chart-zprof').innerHTML = pSvg;

  // Counterfactual What-If
  const scenarios = [
    ["Batch Notifications (Q11 → ≤2)", {...inp, q11: Math.min(inp.q11, 2)}],
    ["Session Friction (Q9 → ≤2)", {...inp, q9: Math.min(inp.q9, 2)}],
    ["Cut Daily Time (−1.5 hrs)", {...inp, hrs: Math.max(0.5, inp.hrs - 1.5)}],
    ["Protect Sleep (Q20 → ≤2)", {...inp, q20: Math.min(inp.q20, 2)}],
    ["Combined Protocol (All Above)", {...inp, hrs: Math.max(0.5, inp.hrs - 1.5),
      plats: inp.plats.filter(p => p !== 'TikTok' && p !== 'Snapchat'),
      q9: Math.min(inp.q9, 2), q11: Math.min(inp.q11, 2), q15: Math.min(inp.q15, 2), q20: Math.min(inp.q20, 2)}]
  ];
  let wfSvg = `<svg viewBox="0 0 500 205">`;
  scenarios.forEach(([lbl, sInp], idx) => {
    const pNew = predictLR(sInp) * 100;
    const diff = pNew - p100;
    const y = 16 + idx * 37;
    const barW = Math.min(200, Math.abs(diff) * 2.8);
    wfSvg += `<text x="195" y="${y+14}" text-anchor="end" font-size="10" fill="#161B22">${lbl}</text>`;
    wfSvg += `<rect x="205" y="${y+2}" width="${Math.max(2, barW)}" height="18" fill="${diff < -1 ? '#1E6B43' : '#7F8C8D'}" rx="3"/>`;
    wfSvg += `<text x="${212 + barW}" y="${y+15}" font-size="10" font-weight="bold" fill="#1E6B43">${diff.toFixed(1)} pp (→ ${pNew.toFixed(1)}%)</text>`;
  });
  wfSvg += `</svg>`;
  document.getElementById('chart-whatif').innerHTML = wfSvg;

  // Tailored Guidance
  const recs = [];
  if (inp.q11 >= 3) recs.push("<b>Default Notification Batching:</b> Offline restlessness (Q11) is your strongest risk driver. Replace instant push alerts with scheduled notification digests.");
  if (inp.plats.includes('TikTok') || inp.plats.includes('Instagram')) recs.push("<b>Switch to Chronological Feeds:</b> Even at equal daily hours, TikTok (+0.30) and Instagram (+0.27) predict higher attention difficulty. Disable autoplay short-form streams.");
  if (inp.q9 >= 3) recs.push("<b>Intentional Entry Friction:</b> Add 15-minute session stopping prompts to interrupt automatic purposeless scrolling (Q9).");
  if (inp.q20 >= 3) recs.push("<b>Bedroom Screen Cutoff:</b> Keep mobile feeds outside the sleeping area 60 minutes prior to bedtime.");
  if (!recs.length) recs.push("<b>Regulated Low-Risk Pattern:</b> Your profile aligns with Cluster 0. Maintain current notification and session boundaries.");
  document.getElementById('sim-recs').innerHTML = recs.map(r => `<li>${r}</li>`).join('');
}

updateExplorer();
runSim();
</script>
</body>
</html>
"""

final_html = (
    html_template
    .replace("__DATA_JSON__", json.dumps(records, separators=(",", ":")))
    .replace("__MODEL_JSON__", json.dumps(model_payload, separators=(",", ":")))
)

with open(HTML_OUT, "w", encoding="utf-8") as f:
    f.write(final_html)

print(f"Saved offline HTML dashboard ({len(final_html)//1024} KB):", HTML_OUT)
