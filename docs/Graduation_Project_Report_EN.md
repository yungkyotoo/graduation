# Social Media Use Intensity, Algorithmic Platform Architecture, Attention Difficulty, and Mood: An Empirical and Machine Learning Study on the Role of Relationship Status

**Abstract**

As social media platforms and AI-driven recommendation systems become central to daily routines, concerns have grown regarding their association with sustained attention and personal relationships. This study examines how daily social media duration and platform architecture relate to attention difficulty, sleep disruption, and depressive mood, and tests whether these associations differ across relationship status groups (single, in a relationship, married). The empirical analysis uses a publicly available online survey dataset collected between April and November 2022, immediately before the widespread adoption of generative AI tools. After excluding divorced respondents due to small cell size (n = 7) and one implausible age entry (n = 1), the analytical sample comprises N = 473 participants, including 290 university students. The methodology combines econometric and statistical models (Spearman rank correlation, OLS regression with HC3 robust standard errors, 5,000-resample parallel bootstrap mediation, ANCOVA, moderation tests, ordinal logistic regression, and Holm-Bonferroni correction) with a leakage-free machine learning and behavioral clustering pipeline, culminating in an interactive Streamlit decision-support web application.

Results show that longer daily social media duration is positively associated with attention difficulty (B = 0.189, beta = 0.302, Holm p < .001, R2 = 0.180). This relationship holds when evaluated on domain-general concentration items without social media wording (B = 0.168, p < .001), within the university student subgroup (B = 0.137, p < .001), and in ordinal logit models (OR = 1.28 to 1.42). Parallel bootstrap mediation indicates that compulsive usage habits, specifically restlessness when offline (indirect effect = 0.104, 95% CI [0.074, 0.137]) and purposeless scrolling (indirect effect = 0.048, 95% CI [0.027, 0.073]), account for the link between duration and attention difficulty. From an Information Systems perspective, holding daily usage duration, age, gender, and relationship status constant, short-form visual feed platforms remain independently associated with higher attention difficulty (TikTok: B = +0.299, p = .007; Instagram: B = +0.269, p = .025), whereas Reddit, Discord, Twitter, and YouTube exhibit null effects (p > .45). Attention difficulty strongly predicts sleep issues (beta = 0.304) and depressive mood (beta = 0.399). Although married respondents report lower attention difficulty in unadjusted comparisons (2.77 vs. 3.46), ANCOVA demonstrates that this gap disappears after controlling for age and usage duration (F = 0.07, p = .930, partial eta2 = .000). In 5-fold cross-validation, adding behavioral habit indicators to passive usage metadata increases high-attention-risk classification performance from ROC-AUC = 0.667 to 0.805, with permutation importance confirming offline restlessness as the top predictor. K-Means clustering identifies three distinct user profiles (Regulated Low-Risk Users, Moderate Habitual Scrollers, and High-Risk Compulsive Short-Form Users). Because the data are cross-sectional, estimates reflect associations rather than causal effects. Interface design principles for attention-sensitive systems and future longitudinal research integrating generative AI usage and relationship quality scales are discussed.

**Keywords:** social media use, algorithmic platform architecture, attention difficulty, compulsive use, relationship status, machine learning, information systems.

[[PAGEBREAK]]

## 1. Introduction

### 1.1 Background and Problem Statement

Digital platforms mediate a large share of daily communication, entertainment, and information retrieval. Over the past decade, mobile interfaces have shifted from static social graphs toward algorithmically ranked, short-form visual streams designed to maximize session frequency and dwell time. Alongside this architectural shift, users and educators increasingly report difficulties in sustaining focus on single tasks, heightened restlessness away from mobile devices, and spillover strain in face-to-face interactions. Popular commentary frequently attributes these experiences to a shrinking human attention span. In scientific terms, however, attention is not a single fixed clock; rather, digital environments challenge sustained cognitive control, increase task-switching costs, and encourage habitual checking loops.

A recurring question is whether these attentional challenges also intersect with personal relationships and emotional well-being. On one hand, habitual phone checking during shared time can erode interpersonal presence; on the other hand, demographic comparisons across single, partnered, and married individuals in survey data are often confounded by life-stage differences such as age and work routines. Furthermore, treating all screen time as uniform obscures an important Information Systems distinction: spending three hours on an AI-curated short-form video feed involves different interaction mechanics than spending three hours in text-based discussion communities or long-form video environments.

### 1.2 Research Objectives and Research Questions

The objective of this graduation project is twofold. First, it empirically tests how daily social media duration, compulsive engagement habits, platform architecture, and relationship status relate to self-reported attention difficulty, sleep disruption, and depressive mood. Second, it translates the empirical models into a reproducible data science pipeline and an interactive decision-support web application that estimates individual attention risk and simulates behavioral or interface interventions. Specifically, the study addresses four research questions:

1. To what extent is daily social media duration associated with attention difficulty, and is this association mediated by compulsive usage habits (purposeless scrolling and offline restlessness)?
2. When holding total daily usage time and demographics constant, do algorithmic short-form visual platforms (such as TikTok and Instagram) exhibit a stronger association with attention difficulty than text- or community-oriented platforms?
3. Do differences in attention difficulty and mood across relationship status groups (single, in a relationship, married) reflect an independent interpersonal effect or demographic confounding by age and usage volume?
4. How accurately can machine learning classifiers identify high attention difficulty risk without item-level data leakage, and what behavioral user profiles emerge from unsupervised clustering?

### 1.3 Significance for Information Systems

From an Information Systems standpoint, user attention is both a scarce cognitive resource and a primary target of platform optimization. If attention difficulty were purely a linear function of hours spent online, simple daily time caps would suffice. If instead attention difficulty is driven by withdrawal-like restlessness and concentrated among short-form algorithmic feeds even at equal daily hours, effective mitigation requires interface-level changes such as notification batching, session stopping cues, and user-controlled feed modes. By combining econometric hypothesis testing with leakage-free predictive modeling and an interactive counterfactual simulator, this project bridges behavioral analysis and practical system design.

### 1.4 Scope and Organization

The empirical study analyzes N = 473 respondents from an April to November 2022 online survey, establishing a pre-generative-AI baseline of algorithmic social media engagement. Chapter 2 reviews relevant literature and states six hypotheses (H1 to H6). Chapter 3 details data cleaning, scale reliability, econometric specifications, machine learning architecture, and the Streamlit software artifact. Chapter 4 presents all statistical, predictive, and clustering results alongside nine high-resolution figures. Chapter 5 discusses theoretical implications, builds a conceptual bridge to generative AI cognitive offloading, and proposes four attention-sensitive interface guidelines. Chapters 6 and 7 outline study limitations, future research directions, and conclusions.

## 2. Theoretical Framework and Literature Review

### 2.1 Sustained Attention, Media Multitasking, and Smartphone Presence

Cognitive research distinguishes sustained attention and executive filtering from popular myths about fixed attention spans. In a foundational experimental study, Ophir, Nass, and Wagner (2009) showed that heavy media multitaskers performed worse on task-switching and distractor-filtering tasks than light multitaskers, suggesting greater susceptibility to irrelevant environmental stimuli. Subsequent experimental work by Ward, Duke, Gneezy, and Bos (2017) demonstrated a "brain drain" effect: the mere physical presence of one's own smartphone on a desk reduced available working memory capacity and fluid intelligence performance, even when the phone remained silent and untouched. Monitoring or inhibiting the urge to check a device consumes finite attentional resources.

### 2.2 Compulsive Use and Fear of Missing Out

Total duration online captures exposure volume, yet two users with identical screen hours may engage in markedly different cognitive patterns. Goal-directed communication or information search differs from automatic, cue-triggered checking. Przybylski, Murayama, DeHaan, and Gladwell (2013) conceptualized Fear of Missing Out (FoMO) as a pervasive apprehension that others might be having rewarding experiences from which one is absent, linking FoMO to ambivalent, distracted social media engagement during daily activities and lectures. When users open applications without a clear intention (purposeless scrolling) or experience psychological restlessness when disconnected, attention fragmentation intensifies beyond what raw duration alone explains.

### 2.3 Persuasive Interface Design and Short-Form Algorithmic Feeds

Information Systems research emphasizes that digital behavior is co-produced by user habits and system architecture. Short-form visual platforms such as TikTok and Instagram Reels combine infinite scrolling, autoplay, and rapid machine-learning feedback loops that adapt content within seconds of user hesitation. Unlike threaded discussion forums (e.g., Reddit) or channel-based chat tools (e.g., Discord) that require intentional topic selection and sustained reading, short-form feeds deliver high-frequency context switches and variable-ratio rewards. Recent empirical studies reinforce this distinction: Chen, Li, Guo, and Wang (2023) found that short-form video addiction impairs executive attention control, while Xie et al. (2023) documented that short-form video dependence undermines attentional control and increases academic procrastination among university undergraduates.

### 2.4 Attention Difficulty, Sleep Disruption, and Affective Well-Being

Attentional strain rarely occurs in isolation from sleep and mood. Evening screen exposure, cognitive hyperarousal, and fragmented daytime focus reinforce depressive and anxious symptoms. In a systematic review, Keles, McCrae, and Grealish (2020) identified time spent, active/passive investment, and addictive engagement on social media as consistent correlates of depression, anxiety, and psychological distress. Using a longitudinal cross-lagged network design, Qu, Liu, and Jia (2023) further showed reciprocal feedback loops between short-video addiction behaviors, sleep-related fatigue, and depressive symptoms over time.

### 2.5 Digital Distraction in Close Relationships and Demographic Confounding

In close romantic and friendship contexts, mobile distraction often manifests as "phubbing" (snubbing a conversational partner in favor of one's phone). Roberts and David (2016) demonstrated that partner phubbing increases phone-related conflict, lowers relationship satisfaction, and indirectly depresses life satisfaction and mood. However, in general population surveys that record demographic relationship status (single, in a relationship, married) rather than dyadic relationship quality, direct group comparisons face a major methodological hazard. Married respondents in convenience samples are typically substantially older than single or dating students. Because both digital media intensity and self-reported attention difficulties decline with age, failing to control for age and usage duration can produce spurious claims that marriage buffers against digital distraction.

### 2.6 From Algorithmic Feeds to Generative AI: Cognitive Offloading

While algorithmic social feeds compete for attention by capturing perceptual focus, newer generative AI systems interact with cognition through cognitive offloading, the delegation of memory, synthesis, and reasoning tasks to external tools. Abbas, Jam, and Khan (2024) found that heavy reliance on generative AI among university students under academic pressure was associated with procrastination, memory loss, and lower academic performance. Similarly, Gerlich (2025) reported a strong negative correlation between frequent AI tool use, cognitive offloading, and critical thinking scores, particularly among younger adults. Analyzing a dataset collected in April to November 2022 therefore provides a clean empirical benchmark of pre-generative-AI algorithmic attention fragmentation, clarifying the baseline onto which AI offloading is now layered.

### 2.7 Research Hypotheses

Drawing on the literature reviewed above, six hypotheses are formulated:

- **H1:** Daily social media usage duration is positively associated with attention difficulty, controlling for age, gender, and relationship status.
- **H2:** Compulsive usage patterns (purposeless scrolling and restlessness when offline) mediate the positive association between daily usage duration and attention difficulty.
- **H3:** Attention difficulty is positively associated with sleep disruption and depressive mood, controlling for usage duration and demographics.
- **H4:** Apparent differences in attention difficulty across relationship status groups (single, in a relationship, married) are confounded by age and usage duration rather than reflecting an independent effect of relationship status.
- **H5:** Relationship status moderates the slope between daily usage duration and attention difficulty (tested with family-wise multiple-testing adjustment).
- **H6:** Holding daily usage duration and demographics constant, active use of algorithmic short-form visual platforms (TikTok, Instagram) is positively associated with attention difficulty, whereas text- and community-oriented platforms show no positive excess effect.

## 3. Methodology

### 3.1 Research Design and Conceptual Framework

The study employs a quantitative, cross-sectional research design structured in three analytical layers: (1) parametric and non-parametric econometric testing with robust inference and multiple-testing correction, (2) supervised machine learning classification with out-of-fold permutation explainability and unsupervised behavioral clustering, and (3) deployment of an interactive decision-support software prototype.

### 3.2 Dataset, Collection Window, and Sample Flow

The data originate from the publicly available "Social Media and Mental Health" survey (`smmh.csv`), comprising 481 raw responses across 21 items. Inspection of item timestamps confirms that responses were collected between **April 18, 2022, and November 12, 2022**, immediately preceding the public release of ChatGPT on November 30, 2022. Two transparent exclusion criteria were applied prior to modeling:

1. Respondents in the *Divorced* category were excluded because the cell size (n = 7) was insufficient for stable multi-group ANCOVA and interaction estimation (remaining n = 474).
2. One respondent reporting an age of 91 while classified as a single university student was excluded as an implausible data-entry outlier (n = 1; remaining **N = 473**, with zero missing values across core variables).

In the final analytical sample (N = 473), mean age is 25.7 years (SD = 9.1, range 13 to 65). By relationship status, 284 respondents are single (60.0%), 101 are married (21.4%), and 88 are in a relationship (18.6%). By gender, 261 identify as female (55.2%), 206 as male (43.6%), and 6 as non-binary or other (1.3%). By occupation, 290 are university students (61.3%), 126 are salaried workers (26.6%), 49 are school students (10.4%), and 8 are retired (1.7%).

### 3.3 Measures and Scale Reliability

Survey items Q9 through Q20 use 5-point Likert scales ranging from 1 (lowest frequency/intensity) to 5 (highest frequency/intensity):

- **Daily Usage Duration (`daily_hours`):** Recorded in six ordered brackets and coded to hour midpoints (`< 1 hr` = 0.5, `1-2 hrs` = 1.5, `2-3 hrs` = 2.5, `3-4 hrs` = 3.5, `4-5 hrs` = 4.5, `> 5 hrs` = 6.0). Sensitivity models also treat the six brackets as categorical dummy variables without midpoint assumptions.
- **Attention Difficulty (`attention_difficulty`):** Mean of three items: Q10 (distracted by social media when busy), Q12 (how easily distracted in general), and Q14 (difficulty concentrating on things). Internal consistency is good (**Cronbach's alpha = 0.808**). To verify that findings are not inflated by social-media wording in Q10, a two-item **Pure Domain-General Attention** score (Q12 and Q14 only) is also constructed (**Cronbach's alpha = 0.787**).
- **Compulsive Use (`compulsive_use`):** Comprises Q9 (using social media without a specific purpose) and Q11 (feeling restless when unable to use social media for a while). Because the two-item composite shows modest reliability (**Cronbach's alpha = 0.526**), Q9 and Q11 are modeled both jointly and as separate parallel mediators.
- **Sleep and Affective Outcomes:** Sleep disruption is measured via Q20 (frequency of sleep issues), depressive mood via Q18 (feeling depressed or down), worry via Q13, and overall affective strain via a three-item **Negative Mood Composite** (Q13, Q18, Q19; **Cronbach's alpha = 0.747**). Digital interpersonal orientation is captured by Q15 (upward social comparison) and Q17 (validation seeking).
- **Platform Architecture (`Q7`):** Multi-select platform strings were parsed into binary indicators for TikTok, Instagram, Snapchat, Facebook, YouTube, Discord, Twitter/X, and Reddit, total platform count, and a **Short-Form Visual Feed Index** (0 to 3, summing TikTok, Instagram, and Snapchat).

### 3.4 Statistical Analysis Strategy

Bivariate monotonic associations are assessed with Spearman rank correlations (rho). Primary linear models are estimated via Ordinary Least Squares (OLS) with heteroskedasticity-consistent **HC3 robust standard errors** (`statsmodels`). Multicollinearity is checked using Variance Inflation Factors (VIF). Parallel and composite mediation models (H2) use **5,000 non-parametric bootstrap resamples** controlling for age, gender, and relationship status. Group comparisons (H4) combine Kruskal-Wallis tests with Type II ANCOVA adjusting for age, usage duration, gender, and occupation. Robustness checks add ordinal logistic regression (`OrderedModel`) and Holm-Bonferroni step-down correction across primary hypothesis tests.

### 3.5 Machine Learning and Behavioral Clustering Pipeline

To build a predictive component free of target leakage, high attention difficulty risk is defined as `attention_difficulty >= 4.0` (167 of 473 respondents, or 35.3%). All three attention items (Q10, Q12, Q14) are strictly excluded from predictor matrices. Two feature tiers are benchmarked under **Stratified 5-Fold Cross-Validation** (`random_state = 42`), with `StandardScaler` fitted strictly inside each training fold:

- **Tier A (Observable Digital Footprint, 12 features):** Age, gender, relationship status indicators, university student status, daily usage duration, total platform count, and individual platform flags (TikTok, Instagram, Snapchat, YouTube, Reddit).
- **Tier B (Full Behavioral Profile, 17 features):** Tier A plus purposeless scrolling (Q9), offline restlessness (Q11), social comparison (Q15), validation seeking (Q17), and sleep issues (Q20).

Three classifiers (regularized Logistic Regression, Random Forest, and Gradient Boosting) are evaluated on out-of-fold ROC-AUC, PR-AUC, F1-score, and Balanced Accuracy. Model-agnostic explainability is computed via out-of-fold **Permutation Feature Importance** (30 shuffles per fold). Unsupervised user segmentation applies K-Means clustering across eight standardized behavioral dimensions, evaluating k = 2 to 6 via Silhouette score and within-cluster inertia.

### 3.6 Interactive Decision-Support Software Artifact

The trained scikit-learn pipelines and standardized cluster centroids are serialized (`joblib`) and integrated into a four-tab English web application built with Streamlit 1.58 and Plotly (`04_dashboard_app.py`). The system provides live cohort filtering with dynamic ANCOVA estimation, personal attention risk prediction with percentile ranking, cluster matching, and a counterfactual "What-If" simulator that quantifies risk reductions under specific habit and interface changes.

## 4. Empirical Results

### 4.1 Descriptive Statistics and Correlations

Across the analytical sample (N = 473), estimated daily social media use averages 3.55 hours (SD = 1.74). Mean scores on the 1-to-5 scale are 3.31 (SD = 1.09) for attention difficulty, 3.07 (SD = 0.97) for compulsive use, 3.20 (SD = 1.46) for sleep issues, 3.26 (SD = 1.31) for depressive mood, and 3.56 (SD = 1.28) for worry (Table 1). Respondents use an average of 1.32 short-form visual platforms (SD = 0.97).

| Variable | Mean | SD | Min | Max | Scale / Unit |
|---|---|---|---|---|---|
| Daily Social Media Usage | 3.55 | 1.74 | 0.50 | 6.00 | Hours / day (midpoint) |
| Compulsive Use (Q9, Q11) | 3.07 | 0.97 | 1.00 | 5.00 | 1 to 5 Likert (alpha = .53) |
| Attention Difficulty (Q10, Q12, Q14) | 3.31 | 1.09 | 1.00 | 5.00 | 1 to 5 Likert (alpha = .81) |
| Sleep Issues (Q20) | 3.20 | 1.46 | 1.00 | 5.00 | 1 to 5 Likert |
| Depressive Mood (Q18) | 3.26 | 1.31 | 1.00 | 5.00 | 1 to 5 Likert |
| Worry Level (Q13) | 3.56 | 1.28 | 1.00 | 5.00 | 1 to 5 Likert |
| Short-Form Platforms Used | 1.32 | 0.97 | 0.00 | 3.00 | Count (TikTok, IG, Snap) |

*Table 1. Descriptive statistics of core study variables (N = 473).*

As illustrated in Figure 1, Spearman rank correlations indicate positive associations between daily usage duration and compulsive use (rho = 0.46), attention difficulty (rho = 0.37), depressive mood (rho = 0.31), worry (rho = 0.30), and short-form platform count (rho = 0.30), alongside a weaker correlation with sleep issues (rho = 0.16). Attention difficulty correlates strongly with compulsive use (rho = 0.61), worry (rho = 0.49), and depressive mood (rho = 0.47).

[[FIGURE:fig1_correlation_matrix.png|Figure 1. Spearman rank correlation matrix across core study variables (N = 473).]]

### 4.2 Daily Usage Duration and Attention Difficulty (H1)

Table 2 reports HC3 OLS estimates for H1. Controlling for age, gender, and relationship status, daily usage duration significantly predicts higher attention difficulty (B = 0.189, SE = 0.030, z = 6.32, p < .001, standardized beta = 0.302), supporting **H1**. Each additional hour of daily use corresponds to nearly a fifth of a scale point increase in attention difficulty, and the model accounts for 18.0% of variance (adjusted R2 = 0.169). Age is negatively associated with attention difficulty (B = -0.023, p = .002), whereas gender and relationship status show no direct effects (p > .70). Variance Inflation Factors range from 1.02 to 2.33 across all covariates, confirming the absence of multicollinearity. Figure 2 displays the monotonic rise in mean attention difficulty from respondents using social media less than 1 hour per day (M = 1.95) to those exceeding 5 hours per day (M = 3.71).

| Predictor | B | Robust SE (HC3) | z | p-value | 95% CI |
|---|---|---|---|---|---|
| Intercept | 3.244 | 0.227 | 14.32 | < .001 | [2.800, 3.688] |
| Daily Usage Duration (hours) | 0.189 | 0.030 | 6.32 | < .001 | [0.130, 0.247] |
| Age (years) | -0.023 | 0.007 | -3.09 | .002 | [-0.037, -0.008] |
| Gender: Male (ref: Female) | 0.006 | 0.099 | 0.06 | .950 | [-0.187, 0.199] |
| Gender: Other (ref: Female) | -0.083 | 0.273 | -0.30 | .762 | [-0.617, 0.452] |
| Status: In a Relationship (ref: Single) | -0.023 | 0.125 | -0.18 | .854 | [-0.269, 0.222] |
| Status: Married (ref: Single) | -0.060 | 0.169 | -0.36 | .722 | [-0.392, 0.272] |

*Table 2. Multiple linear regression predicting attention difficulty with HC3 robust standard errors (N = 473; R2 = 0.180, Adjusted R2 = 0.169).*

[[FIGURE:fig2_usage_vs_attention.png|Figure 2. Mean attention difficulty across daily social media duration categories with 95% confidence intervals (N = 473).]]

### 4.3 Parallel Mediation via Compulsive Usage Habits (H2)

Table 3 summarizes the 5,000-resample bootstrap mediation models controlling for age, gender, and relationship status. Using the composite compulsive-use score, the indirect path is statistically significant (ab = 0.153, 95% CI [0.117, 0.190]) while the remaining direct path becomes small and non-significant (c' = 0.036, p = .200). When purposeless scrolling (Q9) and offline restlessness (Q11) are tested separately in single-mediator models, each shows partial mediation because direct effects remain statistically significant (c' = 0.115, p < .001 for Q9; c' = 0.072, p = .009 for Q11). When both habits enter simultaneously in the parallel mediation model, both carry significant unique indirect effects, with offline restlessness accounting for more than twice the indirect effect of purposeless scrolling (0.104 vs. 0.048), supporting **H2**.

| Model Specification | Mediator Variable | Indirect Effect (ab) | 95% Bootstrap CI | Direct Effect c' (p) |
|---|---|---|---|---|
| Composite Model | Compulsive Use (mean Q9, Q11) | 0.153 | [0.117, 0.190] | 0.036 (.200) |
| Single Mediator A | Purposeless Scrolling (Q9) | 0.073 | [0.048, 0.103] | 0.115 (< .001) |
| Single Mediator B | Restlessness Offline (Q11) | 0.116 | [0.084, 0.150] | 0.072 (.009) |
| Parallel Mediation | Purposeless Scrolling (Q9) | 0.048 | [0.027, 0.073] | 0.037 (.178) |
| Parallel Mediation | Restlessness Offline (Q11) | 0.104 | [0.074, 0.137] | 0.037 (.178) |

*Table 3. Bootstrap mediation estimates linking daily usage duration to attention difficulty (5,000 resamples; adjusted for age, gender, and relationship status).*

### 4.4 Sleep Disruption and Depressive Mood Outcomes (H3)

Controlling for daily usage duration, age, gender, and relationship status, attention difficulty strongly predicts sleep issues (B = 0.408, standardized beta = 0.304, Holm p < .001, R2 = 0.146), single-item depressive mood (B = 0.481, beta = 0.399, Holm p < .001, R2 = 0.306), and the three-item negative mood composite (B = 0.508, beta = 0.529, p < .001, R2 = 0.453). These estimates strongly support **H3**.

### 4.5 Relationship Status Comparisons and Age Confounding (H4)

In unadjusted non-parametric comparisons (Figure 3), married respondents report substantially lower daily usage (M = 2.44 hours vs. 3.81 for single and 3.98 for partnered respondents; Kruskal-Wallis H = 55.20, p < .001) and lower attention difficulty (M = 2.77 vs. 3.46 and 3.47; H = 29.38, p < .001). However, demographic diagnostics reveal severe age confounding: married respondents have a mean age of 38.6 years (SD = 10.5), compared with 22.3 years among both single (SD = 4.9) and partnered (SD = 2.6) respondents, and age correlates negatively with both usage duration (rho = -0.284, p < .001) and attention difficulty (rho = -0.190, p < .001).

[[FIGURE:fig3_relationship_boxplots.png|Figure 3. Unadjusted distributions of attention difficulty and daily usage duration across relationship status groups.]]

Table 4 and Figure 4 show the effect of covariate adjustment via Type II ANCOVA. In the unadjusted ANOVA for attention difficulty, relationship status appears highly significant (F = 17.20, p < .001, partial eta2 = .068). Once age, daily usage duration, and gender are controlled, the relationship status effect collapses to zero (F = 0.07, p = .930, partial eta2 = .000; adjusted means: Single = 3.33, In a relationship = 3.30, Married = 3.27). Adding occupation status yields the same null result (F = 0.09, p = .913). Identical confounding patterns emerge for pure domain-general attention, sleep issues, depressive mood, social comparison, and validation seeking, confirming **H4**.

| Outcome Variable | Unadjusted F (p) | Unadjusted eta2 | ANCOVA F (p) | Adjusted eta2 |
|---|---|---|---|---|
| Attention Difficulty (3-item) | 17.20 (< .001) | .068 | 0.07 (.930) | .000 |
| Pure General Attention (Q12, Q14) | 15.21 (< .001) | .061 | 0.12 (.883) | .001 |
| Sleep Issues (Q20) | 10.70 (< .001) | .044 | 1.74 (.177) | .007 |
| Depressive Mood (Q18) | 28.15 (< .001) | .107 | 2.06 (.129) | .009 |

*Table 4. Unadjusted ANOVA versus age-, duration-, and gender-adjusted ANCOVA across relationship status groups (N = 473).*

[[FIGURE:fig4_ancova_raw_vs_adjusted.png|Figure 4. Comparison of unadjusted means (Panel A) and age-, duration-, and gender-adjusted ANCOVA means (Panel B) across relationship status groups.]]

### 4.6 Moderation Analysis (H5)

Testing whether the slope between daily usage duration and attention difficulty varies across relationship status groups yields a borderline raw Omnibus F-statistic (F = 3.027, raw p = .0494; Married interaction B = 0.142, p = .055; Figure 5). After applying the Holm-Bonferroni correction across primary family-wise hypothesis tests, the interaction is not statistically significant (Holm-adjusted p = .0988). Thus, **H5** is not supported.

[[FIGURE:fig5_moderation_plot.png|Figure 5. Age-adjusted predicted attention difficulty across daily usage hours by relationship status (H5 moderation test).]]

### 4.7 Algorithmic Platform Architecture at Equal Usage Duration (H6)

To evaluate whether interface architecture matters beyond total screen hours, individual platform indicators were entered into regressions holding daily usage duration, age, gender, and relationship status constant (Table 5 and Figure 6). Among respondents spending the exact same daily hours on social media, **TikTok users** report +0.299 points higher attention difficulty (95% CI [+0.080, +0.518], p = .0074) and **Instagram users** report +0.269 points higher attention difficulty (95% CI [+0.033, +0.505], p = .0252). The Short-Form Visual Feed Index (0 to 3) remains a significant positive predictor after Holm-Bonferroni adjustment (B = 0.154, beta = 0.138, raw p = .0030, Holm p = .0091). Conversely, YouTube, Discord, Twitter/X, and Reddit display near-zero, non-significant coefficients (all p > .45), supporting **H6**.

| Platform | Active Users (n) | Adjusted B (Hours & Age Controlled) | 95% CI | p-value |
|---|---|---|---|---|
| TikTok (short-form video feed) | 93 | +0.299 | [+0.080, +0.518] | .0074 |
| Instagram (visual / Reels feed) | 353 | +0.269 | [+0.033, +0.505] | .0252 |
| Facebook | 401 | +0.239 | [-0.026, +0.504] | .0777 |
| Snapchat | 178 | +0.157 | [-0.045, +0.359] | .1267 |
| Discord | 196 | -0.053 | [-0.257, +0.151] | .6089 |
| YouTube | 405 | -0.067 | [-0.332, +0.198] | .6184 |
| Twitter / X | 128 | -0.072 | [-0.269, +0.124] | .4688 |
| Reddit | 126 | -0.085 | [-0.306, +0.137] | .4542 |

*Table 5. Adjusted platform associations with attention difficulty holding daily usage duration, age, gender, and relationship status constant (N = 473).*

[[FIGURE:fig6_platform_architecture.png|Figure 6. Forest plot of platform architecture effects on attention difficulty at equal daily usage duration (95% robust confidence intervals).]]

### 4.8 Robustness and Sensitivity Checks

Seven supplementary checks confirm the stability of the core econometric results:

1. **Construct purity (Pure General Attention, Q12 + Q14):** Excluding Q10 (which mentions social media) leaves both daily usage duration (B = 0.168, p < .001, R2 = 0.149) and the short-form visual platform index (B = 0.149, p = .0077) statistically significant.
2. **Subgroup stability:** H1 holds within the 18-to-35 age bracket (N = 391; B = 0.162, p < .001), within university students exclusively (N = 290; B = 0.137, p < .001), and after excluding two respondents who answered "No" to Q6 despite reporting daily platform usage (N = 471; B = 0.181, p < .001).
3. **Ordinal logistic regression:** Treating each 1-to-5 item as strictly ordinal confirms significant positive odds ratios per daily hour for concentration difficulty Q14 (OR = 1.28, 95% CI [1.15, 1.42]), general distractibility Q12 (OR = 1.32, [1.19, 1.47]), and social-media distraction Q10 (OR = 1.42, [1.27, 1.57]).
4. **Non-linear categorical duration coding:** Replacing midpoint hours with dummy variables relative to `< 1 hr` shows monotonic step increases from +0.794 (`1-2 hrs`) and +1.186 (`2-3 hrs`) up to +1.545 (`> 5 hrs`, all p < .001).
5. **Digital interpersonal orientation:** Social comparison (Q15) and validation seeking (Q17) correlate positively with attention difficulty (rho = 0.34 and 0.25, p < .001) and depressive mood (rho = 0.40 and 0.26, p < .001), and neither differs across relationship status once age and usage time are controlled (p = .313 and .317).

### 4.9 Machine Learning Risk Prediction and Feature Explainability

Table 6 and Figure 7 present the Stratified 5-Fold Cross-Validation benchmark predicting High Attention Difficulty Risk (`score >= 4.0`; 35.3% prevalence) with zero attention-item leakage. Models trained exclusively on Tier A (observable demographics, daily hours, and platform indicators) achieve moderate discrimination (Logistic Regression ROC-AUC = 0.667; Random Forest ROC-AUC = 0.658). Incorporating behavioral habit indicators in Tier B produces a substantial +0.138 gain in ROC-AUC, reaching **0.805 (SD = 0.032)** for regularized Logistic Regression and **0.793 (SD = 0.032)** for Random Forest (Balanced Accuracy = 74.5%, F1 = 0.675). Predicting high risk on the pure general attention target (`Q12 + Q14 >= 4.0`) yields a comparable 5-fold ROC-AUC of 0.785.

| Feature Set | Classifier | ROC-AUC (Mean ± SD) | PR-AUC | F1-Score | Balanced Accuracy |
|---|---|---|---|---|---|
| Tier A (Observable Only) | Logistic Regression | 0.667 ± 0.044 | 0.497 | 0.543 | 0.622 |
| Tier A (Observable Only) | Random Forest | 0.658 ± 0.026 | 0.478 | 0.536 | 0.599 |
| Tier A (Observable Only) | Gradient Boosting | 0.632 ± 0.024 | 0.433 | 0.344 | 0.544 |
| Tier B (Full Behavioral) | Logistic Regression | 0.805 ± 0.032 | 0.680 | 0.668 | 0.740 |
| Tier B (Full Behavioral) | Random Forest | 0.793 ± 0.032 | 0.652 | 0.675 | 0.745 |
| Tier B (Full Behavioral) | Gradient Boosting | 0.788 ± 0.040 | 0.676 | 0.587 | 0.687 |

*Table 6. Stratified 5-fold cross-validation performance predicting high attention difficulty risk (N = 473).*

[[FIGURE:fig7_ml_roc_curves.png|Figure 7. Out-of-fold ROC curves comparing Tier A (observable digital footprint) and Tier B (full behavioral profile) across three classifiers.]]

Out-of-fold permutation importance (Figure 8) reveals close convergence between machine learning explainability and econometric mediation. **Offline restlessness (Q11)** is the single dominant predictor (mean validation ROC-AUC drop = 0.144 in Logistic Regression and 0.099 in Random Forest), followed by **purposeless scrolling (Q9)**, **sleep issues (Q20)**, **social comparison (Q15)**, **daily usage duration**, and **age**.

[[FIGURE:fig8_ml_feature_importance.png|Figure 8. Out-of-fold permutation feature importance (mean decrease in validation ROC-AUC ± standard error) for top 10 predictors.]]

### 4.10 Behavioral User Typology via K-Means Clustering

Evaluating K-Means solutions across k = 2 to 6 (Figure 9, Panel A) shows the highest binary separation at k = 2 (Silhouette = 0.228) and a clear interpretable three-tier behavioral segmentation at k = 3 (Silhouette = 0.139), partitioning respondents into three profiles that differ significantly across every behavioral and demographic dimension (all Kruskal-Wallis p < .001; Table 7 and Figure 9, Panel B):

1. **Cluster 0: Regulated / Low-Risk Users (n = 98, 20.7%):** Characterized by low daily usage (2.09 hours), minimal offline restlessness (1.50), low attention difficulty (2.01), older mean age (32.0 years), and very low TikTok adoption (3%).
2. **Cluster 1: Moderate Habitual Scrollers (n = 181, 38.3%):** Exhibits moderate daily duration (3.13 hours) and elevated purposeless scrolling (3.48) alongside moderate attention difficulty (3.11), depressive mood (3.29), and 13% TikTok adoption (mean age 25.3 years).
3. **Cluster 2: High-Risk Compulsive Short-Form Users (n = 194, 41.0%):** Displays heavy daily usage (4.68 hours), pronounced purposeless scrolling (4.11) and offline restlessness (3.52), severe attention difficulty (4.16), elevated depressive mood (4.01) and sleep issues (3.78), youngest mean age (23.0 years), and an **11-fold higher TikTok adoption rate (34%)** alongside 86% Instagram usage.

| Behavioral Cluster | n (%) | Daily Hours | Purposeless | Restless | Attention Diff. | Depressed | Sleep Issues | Mean Age | TikTok % |
|---|---|---|---|---|---|---|---|---|---|
| 0. Regulated / Low-Risk | 98 (20.7%) | 2.09 | 2.59 | 1.50 | 2.01 | 1.69 | 2.08 | 32.0 | 3% |
| 1. Moderate Habitual | 181 (38.3%) | 3.13 | 3.48 | 2.18 | 3.11 | 3.29 | 3.19 | 25.3 | 13% |
| 2. High-Risk Compulsive | 194 (41.0%) | 4.68 | 4.11 | 3.52 | 4.16 | 4.01 | 3.78 | 23.0 | 34% |

*Table 7. Mean behavioral, affective, demographic, and platform characteristics across K-Means user profiles (N = 473).*

[[FIGURE:fig9_user_clusters_profile.png|Figure 9. K-Means cluster diagnostics (Panel A) and standardized behavioral Z-score profiles across the three user clusters (Panel B).]]

### 4.11 Interactive Decision-Support Web Application

To operationalize the statistical and predictive models as a working Information Systems artifact, the interactive Streamlit dashboard (`04_dashboard_app.py`) integrates four modules: (1) a live Cohort Explorer that recalculates subgroup metrics and ANCOVA adjusted means dynamically, (2) a Personal Attention Risk Simulator powered by the serialized Logistic Regression and Random Forest ensemble, (3) a counterfactual "What-If" engine quantifying expected percentage-point risk reductions under behavioral and UI interventions, and (4) an interactive model and figure repository. Automated headless verification (`Streamlit AppTest`) confirmed zero runtime exceptions or warnings across interactive state transitions.

## 5. Discussion and System Design Implications

### 5.1 Synthesis of Statistical and Machine Learning Findings

Three overarching insights emerge from the triangulation of econometric and machine learning methods. First, daily social media exposure consistently predicts attention difficulty across continuous, ordinal, subgroup, and domain-general specifications, aligning with cognitive research on media multitasking and smartphone salience (Ophir et al., 2009; Ward et al., 2017). Second, both parallel bootstrap mediation and permutation feature importance demonstrate that raw screen duration is secondary to *how* users interact with platforms: withdrawal-like restlessness when offline (Q11) and automatic purposeless scrolling (Q9) carry the bulk of predictive and explanatory weight, consistent with FoMO-driven checking cycles (Przybylski et al., 2013). Third, platform architecture exerts an independent effect at equal usage hours. Active participation in short-form algorithmic feeds (TikTok and Instagram) predicts elevated attention difficulty, whereas text- and community-oriented platforms (Reddit, Discord, Twitter/X) and primarily longer-form video (YouTube) do not, corroborating recent experimental and survey findings on short-form video feeds and executive attention (Chen et al., 2023; Xie et al., 2023).

Regarding interpersonal demographics, the sharp reversal between unadjusted Kruskal-Wallis tests and age-controlled ANCOVA provides an important methodological lesson. Married participants initially appear protected against digital distraction and depressive mood, yet controlling for age and usage duration reduces the partial eta-squared of relationship status from .068 to .000. Demographic marital status should therefore not be conflated with interpersonal relationship quality.

### 5.2 Conceptual Bridge to Generative AI and Close Relationships

Because the dataset captures user behavior in April to November 2022, right before ChatGPT popularized conversational AI, the findings establish a baseline of *attention capture* under algorithmic social feeds. Contemporary digital environments combine two complementary pressures on human cognition: short-form recommendation algorithms fragment sustained perceptual focus, while generative AI tools invite *cognitive offloading* of reading, writing, and problem-solving (Abbas et al., 2024; Gerlich, 2025). In close romantic relationships and friendships, lowered tolerance for unstimulated attention and habitual device checking fuel partner phubbing, reducing perceived responsiveness and relationship satisfaction (Roberts & David, 2016). Addressing how combined algorithmic feed consumption and generative AI reliance shape face-to-face conversational patience represents a high-priority avenue for next-generation Information Systems research.

### 5.3 Actionable Interface Design Principles for Information Systems

Because platform mechanics and cue-triggered restlessness drive attention risk beyond raw screen hours, effective digital wellbeing interventions must operate at the system interface layer:

1. **Default Notification Batching:** Given that offline restlessness (Q11) is the strongest mediator and classifier feature, mobile operating systems and social applications should batch non-urgent social notifications into scheduled digests rather than delivering variable-interval push interrupts.
2. **Intentional Stopping Cues and Design Friction:** Infinite scrolling and seamless autoplay eliminate natural decision boundaries. Introducing subtle stopping cues (e.g., session recap cards after 15 minutes of continuous short-form swiping) directly targets purposeless scrolling (Q9).
3. **One-Tap Chronological Feed Mode:** Users on multimodal platforms such as Instagram should be able to default permanently to a chronological following feed without algorithmic short-form video injection.
4. **Scaffolded Cognitive Engagement in AI Interfaces:** Generative AI assistants in educational and workplace systems should offer Socratic or outline-first interaction modes that require active user synthesis before generating complete solutions, mitigating passive cognitive offloading.

## 6. Limitations and Future Research Directions

Several limitations bound the interpretation of this study:

1. **Cross-sectional design:** Associations cannot establish causal direction. Individuals experiencing pre-existing attentional difficulties, sleep disruption, or depressive mood may self-select into rapid, low-effort short-form feeds as an emotion-regulation strategy.
2. **Absence of direct relationship quality and generative AI measures:** The 2022 dataset records demographic relationship status rather than validated dyadic instruments (such as the Partner Phubbing Scale or Relationship Assessment Scale) and predates widespread generative AI adoption.
3. **Self-report and convenience sampling:** Daily hours and concentration difficulties rely on retrospective self-reports rather than objective device telemetry, introducing potential common-method variance.
4. **Brief mediator measurement:** Compulsive use is captured by two survey items (alpha = 0.53), although modeling Q9 and Q11 separately in parallel mediation and permutation importance mitigates composite measurement noise.

Future research should collect longitudinal, dyadic data pairing objective smartphone telemetry (app-level screen time and unlock frequency) with behavioral sustained-attention tasks (e.g., SART), generative AI cognitive-offloading scales, and partner-reported phubbing and relationship satisfaction measures.

## 7. Conclusion

By integrating econometric modeling, zero-leakage machine learning, unsupervised user profiling, and an interactive decision-support dashboard, this graduation project demonstrates that digital attention difficulty is shaped not merely by total hours online, but specifically by compulsive offline restlessness, purposeless scrolling, and algorithmic short-form platform architectures. Apparent differences across single, partnered, and married individuals reflect age structure rather than marital status itself. Designing digital and AI interfaces that respect human attentional boundaries remains an essential challenge for Information Systems practice.

## References

- Abbas, M., Jam, F. A., & Khan, T. I. (2024). Is it harmful or helpful? Examining the causes and consequences of generative AI usage among university students. *International Journal of Educational Technology in Higher Education*, 21(1), 10. https://doi.org/10.1186/s41239-024-00444-7
- Chen, Y., Li, M., Guo, F., & Wang, X. (2023). The effect of short-form video addiction on users' attention. *Behaviour & Information Technology*, 42(16), 2893-2910. https://doi.org/10.1080/0144929X.2022.2151512
- Gerlich, M. (2025). AI tools in society: Impacts on cognitive offloading and the future of critical thinking. *Societies*, 15(1), 6. https://doi.org/10.3390/soc15010006
- Keles, B., McCrae, N., & Grealish, A. (2020). A systematic review: The influence of social media on depression, anxiety and psychological distress in adolescents. *International Journal of Adolescence and Youth*, 25(1), 79-93. https://doi.org/10.1080/02673843.2019.1590851
- Ophir, E., Nass, C., & Wagner, A. D. (2009). Cognitive control in media multitaskers. *Proceedings of the National Academy of Sciences*, 106(37), 15583-15587. https://doi.org/10.1073/pnas.0903620106
- Przybylski, A. K., Murayama, K., DeHaan, C. R., & Gladwell, V. (2013). Motivational, emotional, and behavioral correlates of fear of missing out. *Computers in Human Behavior*, 29(4), 1841-1848. https://doi.org/10.1016/j.chb.2013.02.014
- Qu, D., Liu, B., & Jia, L. (2023). The longitudinal relationships between short video addiction and depressive symptoms: A cross-lagged panel network analysis. *Computers in Human Behavior*, 152, 108059. https://doi.org/10.1016/j.chb.2023.108059
- Roberts, J. A., & David, M. E. (2016). My life has become a major distraction from my cell phone: Partner phubbing and relationship satisfaction among romantic partners. *Computers in Human Behavior*, 54, 134-141. https://doi.org/10.1016/j.chb.2015.07.058
- Ward, A. F., Duke, K., Gneezy, A., & Bos, M. W. (2017). Brain drain: The mere presence of one's own smartphone reduces available cognitive capacity. *Journal of the Association for Consumer Research*, 2(2), 140-154. https://doi.org/10.1086/691462
- Xie, J., Xu, X., Zhang, Y., Tan, Y., Wu, D., Shi, M., & Huang, H. (2023). The effect of short-form video addiction on undergraduates' academic procrastination: A moderated mediation model. *Frontiers in Psychology*, 14, 1298361. https://doi.org/10.3389/fpsyg.2023.1298361
