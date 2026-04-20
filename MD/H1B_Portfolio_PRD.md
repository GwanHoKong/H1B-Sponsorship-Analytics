# H1-B Sponsorship Analytics: Multi-Year Machine Learning Project (2021–2026)

## Product Requirements Document — Final

---

## 1. Executive Summary

This project analyzes six years of USCIS H-1B Employer Data Hub files (FY2021–2026, ~300K employer-year rows) to uncover structural patterns in visa sponsorship behavior that raw approval rates obscure.

The central insight driving the project is that **industry-level average approval rates are misleadingly similar** across sectors in post-lottery data (~95–98%), but **within-industry variance of employer-level approval rates** differs by an order of magnitude — Transport (std ~0.194) vs. Food Services (std ~0.018). This variance dimension is invisible in standard approval-rate analysis.

The project delivers a **two-stage sequential modeling pipeline**:

1. **Stage 1 — Multiclass Logistic Regression**: Predict which variance group (High / Medium / Low) an employer belongs to, using only structural employer features — deliberately excluding NAICS codes to test whether employer characteristics alone serve as a proxy for industry-level approval consistency.

2. **Stage 2 — XGBoost Regressor**: Predict continuous employer-level approval rates using the Stage 1 predicted class probabilities (P(High), P(Medium), P(Low)) as additional input features alongside existing employer features. This tests whether the classification signal improves continuous prediction — connecting the two stages into a coherent pipeline rather than independent tracks.

All work is structured for GitHub public release as a portfolio project suitable for data science internship and entry-level recruiting.

---

## 2. Project Objective

Build a professional, end-to-end analytics and machine learning project that:

- Investigates H-1B sponsorship patterns across industries, geographies, and employer types
- Validates prior hypotheses through fresh EDA on the full multi-year dataset
- Engineers structural features that capture signals beyond raw approval rates
- Compares interpretable models (Logistic Regression) with advanced models (XGBoost)
- Produces GitHub-quality outputs with clean code, reproducible pipelines, and professional documentation

---

## 3. Business / Policy Relevance

### For prospective international students

Choosing an employer and industry for H-1B sponsorship is one of the highest-stakes career decisions for international graduates. This project provides evidence-based guidance on which sectors offer consistent approval outcomes regardless of employer, and which sectors carry significant employer-level risk.

### For policy researchers

The variance-based framing reveals that aggregate approval statistics mask meaningful structural differences. Industries with similar average approval rates can have fundamentally different distributional structures at the employer level — a finding that standard USCIS reporting does not surface.

### For data science portfolio reviewers

The project demonstrates the ability to reframe a problem when naive approaches fail (AUC 0.976 with leaked features → AUC 0.581 without → variance-group reframing), a critical skill in applied data science.

---

## 4. Problem Statement

### 4.1 What failed

Two logistic regression models were built in prior work:

| Model | Features | AUC | Problem |
|---|---|---|---|
| Model 1 | All features including total_denials, total_approvals | 0.976 | Structural shortcut — model counts denials, not learning patterns |
| Model 2 | Structural features only (variance, petition scale, NAICS) | 0.581 | Near-random — binary target (≥95%) has no variance in post-lottery data |

### 4.2 Why it failed

Post-lottery H-1B data has an inherent ceiling: ~97.6% of petitions are approved. The binary target "approval rate ≥ 95%" is not discriminative — most employers exceed this threshold. Structural features cannot separate what is already concentrated.

### 4.3 Reframed question

> "Can employer structural characteristics (filing volume, petition composition, geographic location, approval rate) predict the approval consistency level of the industry that employer operates in — without knowing the industry?"

This reframing shifts from predicting an outcome (approved or not) to predicting a **structural property** (how variable is approval within this employer's sector).

---

## 5. Prior Hypotheses to Test

These findings emerged from prior EDA. They must be **re-validated** through fresh analysis on the full multi-year dataset. None should be assumed true.

| # | Hypothesis | Prior evidence | Re-validation method |
|---|---|---|---|
| H1 | Post-lottery approval rates are uniformly high across industries | Weighted rates ranged 93–99% | Compute per-industry weighted rates across all 6 years |
| H2 | Raw industry and state variables have weak predictive power for binary approval classification | AUC 0.581 with structural features | Reproduce clean logistic regression on full dataset |
| H3 | Within-industry employer-level approval variance differs by 10x+ across sectors | Transport std ~0.194 vs. Food Services ~0.018 | Recompute per-industry std on Train set (2021–2024) |
| H4 | Industry mean approval rate and within-industry std are largely independent | Pearson r = −0.911 in prior analysis | Recompute correlation on full dataset |
| H5 | State and NAICS carry separate, independent signals | NAICS-54 concentration did not explain state rates (r = −0.131) | Reproduce State × NAICS interaction analysis |

---

## 6. Dataset Description

### 6.1 Source files

| File | Fiscal year | Rows | Encoding | Delimiter | Column structure |
|---|---|---|---|---|---|
| H1B_Employer_Data_2021.csv | 2021 | 60,806 | ASCII | Comma | 11 columns: Initial/Continuing Approval/Denial |
| H1B_Employer_Data_2022.csv | 2022 | 59,983 | ASCII | Comma | (same) |
| H1B_Employer_Data_2023.csv | 2023 | 33,332 | ASCII | Comma | (same) |
| H1B_Employer_Data_2024.csv | 2024 | 61,824 | ASCII | Comma | (same) |
| H1B_Employer_Data_2025.csv | 2025 | 62,324 | UTF-16 | Tab | 20 columns: 7 petition types × Approval/Denial + metadata |
| H1B_Employer_Data_2026.csv | 2026 | 24,362 | UTF-16 | Tab | (same) |

**Total: ~302K employer-year rows across 6 fiscal years.**

### 6.2 Column mapping (2025–2026 → 2021–2024 format)

The 2025–2026 files break approvals/denials into 7 petition types. To unify with 2021–2024:

- **Initial Approval** = New Employment Approval + Change of Employer Approval + Amended Approval
- **Initial Denial** = New Employment Denial + Change of Employer Denial + Amended Denial
- **Continuing Approval** = Continuation Approval + Change with Same Employer Approval + New Concurrent Approval
- **Continuing Denial** = Continuation Denial + Change with Same Employer Denial + New Concurrent Denial

### 6.3 Unified schema (after merging)

| Column | Type | Description |
|---|---|---|
| fiscal_year | int | 2021–2026 |
| employer_name | str | Petitioner name (nullable) |
| naics | int | 2-digit NAICS industry code |
| state | str | Petitioner state (nullable for ~4% of rows) |
| city | str | Petitioner city |
| zip | str | Petitioner ZIP code |
| initial_approval | int | Initial petition approvals |
| initial_denial | int | Initial petition denials |
| continuing_approval | int | Continuing petition approvals |
| continuing_denial | int | Continuing petition denials |

---

## 7. Data Risks / Limitations

| Risk | Impact | Mitigation |
|---|---|---|
| Post-lottery data only — no pre-selection stage | Cannot assess lottery probability; approval rates are inflated | Explicitly frame all findings as post-lottery; do not generalize to overall H-1B outcomes |
| Unit of analysis is employer-year, not individual applicant | Cannot track individual petition outcomes | Frame findings at employer/industry level |
| NAICS is 2-digit only — no sub-industry granularity | "Professional, Scientific, and Technical Services" (54) spans very different sub-sectors | Acknowledge as limitation; note that finer NAICS would improve variance grouping |
| ~4% of rows have missing State/City/ZIP | Geographic features lose coverage | Impute or flag; test model with and without geographic features |
| FY2023 has ~33K rows vs. ~60K for other years | Possible data collection difference | Investigate; potentially weight or normalize |
| FY2026 has only ~24K rows (possibly partial year) | Small test set | Report results on both FY2025 and FY2026 for robustness |

---

## 8. Data Cleaning Plan

| Step | Action | Validation |
|---|---|---|
| 1 | Load all 6 files with correct encoding (ASCII/CSV for 2021–2024, UTF-16/TSV for 2025–2026) | Row counts match expected totals |
| 2 | Standardize column names to snake_case | Consistent schema across years |
| 3 | Map 2025–2026 petition-type columns to Initial/Continuing format | Spot-check sums against original totals |
| 4 | Concatenate into single DataFrame with fiscal_year column | Total rows ≈ 302K |
| 5 | Cast approval/denial columns to int; handle NaN employer names | No float columns for counts |
| 6 | Extract 2-digit NAICS code from industry string (2025–2026 format includes label) | Validate against known NAICS codes |
| 7 | Deduplicate: check for exact row duplicates | Report count removed |
| 8 | Handle missing values: State/City/ZIP (~4%), employer_name (~0.01%) | Document missing rates per column |
| 9 | Remove rows with total_cases = 0 (if any) | No division-by-zero in approval_rate |
| 10 | Save cleaned dataset to `data/processed/h1b_merged_clean.csv` | File exists, schema matches |

---

## 9. EDA Plan

EDA is rebuilt from scratch. No prior findings are assumed true.

### 9.1 Dataset-level inspection

- Shape, dtypes, memory usage
- Missing values summary table
- Fiscal year distribution (row counts per year)
- FY2023 anomaly investigation (why ~33K vs. ~60K?)

### 9.2 Approval rate analysis

- Compute per-employer: total_approvals, total_denials, total_cases, approval_rate
- Overall approval rate distribution (histogram)
- Approval rate by fiscal year (line plot)
- Test H1: are approval rates uniformly high across industries?

### 9.3 Industry analysis (NAICS)

- Top industries by petition volume (bar chart)
- Industry-level weighted approval rate (bar chart)
- **Within-industry variance analysis** (core):
  - Per-industry std and variance of employer-level approval rates
  - Std bar chart (Plot A) sorted ascending
  - Variance bar chart (Plot B) sorted ascending
  - Mean approval rate vs. std scatter plot (Plot C) with Pearson r
  - KDE comparison: high-variance vs. low-variance industries (Plot D)
- Test H3: does within-industry variance differ by 10x+ across sectors?
- Test H4: are mean rate and std independent?

### 9.4 Geographic analysis

- Top states by petition volume (bar chart)
- State-level weighted approval rate (horizontal bar, sorted)
- State × Industry heatmap (top 20 states × top industries)
- Test H5: do State and NAICS carry independent signals?
- NAICS-54 concentration vs. state approval rate scatter plot

### 9.5 Employer concentration

- Top employers by total cases (bar chart)
- Employer size distribution (histogram of log_petitions)
- Filing composition: initial vs. continuing share distribution

### 9.6 Variance group exploration

- Industry std distribution (histogram) — identify natural breakpoints
- Proposed 3-group classification: High (std > 0.10), Medium (0.04–0.10), Low (< 0.04)
- Class distribution: how many employers fall in each group?
- If severely imbalanced: test alternative boundaries or 2-class (High vs. Low) simplification
- Per-group summary: mean employer size, mean approval rate, filing composition

### 9.7 Multi-year trends

- Approval rate trend by year (overall and per top-5 industries)
- Employer persistence: how many employers appear in multiple years?
- Year-over-year approval rate change distribution

---

## 10. Feature Engineering Plan

### 10.1 Employer-level derived variables (per row)

| Feature | Formula | Purpose |
|---|---|---|
| total_approvals | initial_approval + continuing_approval | Total approved petitions |
| total_denials | initial_denial + continuing_denial | Total denied petitions |
| total_cases | total_approvals + total_denials | Total petition volume |
| approval_rate | total_approvals / total_cases | Employer approval rate |
| log_petitions | log(total_cases + 1) | Scale-normalized volume |
| initial_share | initial_approval / total_approvals | Filing composition signal |
| continuation_share | continuing_approval / total_approvals | Filing composition signal |
| denial_ratio | total_denials / total_cases | Denial intensity |

### 10.2 Industry-level aggregates (NAICS 2-digit, computed on Train set only)

| Feature | Formula | Purpose |
|---|---|---|
| industry_mean_rate | Mean of employer approval_rates within NAICS | Industry-level baseline |
| industry_std | Std of employer approval_rates within NAICS | Core variance signal |
| industry_var | industry_std² | Variance-group boundary setting |
| industry_cv | industry_std / industry_mean_rate | Normalized dispersion |
| industry_employer_count | Count of employers within NAICS | Industry scale control |

### 10.3 Target variable: variance_group

Computed from industry_std on Train set (FY2021–2024) only:

| Group | Boundary (initial) | Representative industries | Interpretation |
|---|---|---|---|
| **High variance** | std > 0.10 | Transport (48), Admin Svcs (56), Prof/Sci/Tech (54) | Approval outcome depends heavily on specific employer |
| **Medium variance** | 0.04 ≤ std ≤ 0.10 | Health Care, Education, Mfg-Metals, Information | Moderate employer-dependence |
| **Low variance** | std < 0.04 | Food Svcs (72), Real Estate (53), Construction (23), Utilities | Approval nearly uniform across employers |

Each employer row inherits the variance group of its NAICS industry. Validation and Test sets use labels computed from Train data to prevent leakage.

Boundaries are initial estimates. Final boundaries will be confirmed during EDA based on the full distribution of industry_std.

### 10.4 Geographic encoding

- **State**: target-encoded using mean approval_rate within K-fold on Train set (prevents leakage)
- Alternative: State one-hot encoding for comparison experiment

### 10.5 Model input features (classification track)

| Feature | Type | Note |
|---|---|---|
| log_petitions | Continuous | Employer scale proxy |
| initial_share | Continuous (0–1) | Filing composition |
| continuation_share | Continuous (0–1) | Filing composition |
| approval_rate | Continuous (0–1) | Employer's own rate |
| state_encoded | Continuous | Target-encoded state |
| fiscal_year | Integer | Policy change proxy |

**Deliberately excluded from classification inputs:**
- NAICS code (directly determines the target)
- industry_std, industry_mean_rate, industry_var, industry_cv (derived from target)
- total_denials, total_approvals (outcome-entangled in prior experiments)

**Design rationale**: The classification task tests whether employer structural characteristics alone can predict approval consistency level. If the model succeeds without NAICS, it means employer scale and filing patterns serve as a proxy for industry-level variance. If it fails, it confirms that variance is an intrinsic industry property not recoverable from employer-level observables.

### 10.6 Model input features (Stage 2 — regression)

For the XGBoost Regressor predicting continuous approval_rate, three feature sets are compared:

| Feature set | Includes | Purpose |
|---|---|---|
| Raw features | log_petitions, state_encoded, fiscal_year | Baseline — minimal engineering |
| Engineered features | Raw + initial_share, continuation_share, denial_ratio, industry_mean_rate, industry_std | Feature engineering comparison |
| **Stacked features** | **Engineered + P(High), P(Medium), P(Low) from Stage 1 Logistic Regression** | **Tests whether classification signal improves continuous prediction** |

The stacked feature set is the core design innovation: Stage 1 Logistic Regression produces `predict_proba` outputs — three probability columns representing the model's confidence that each employer belongs to the High, Medium, or Low variance group. These probabilities encode a soft, learned representation of the employer's structural position that may carry signal beyond the raw features alone.

Note: The regression target (approval_rate) is not directly derived from industry-level features, so including industry_mean_rate and industry_std does not constitute leakage. The Stage 1 predicted probabilities are computed without NAICS, so they also do not leak industry identity.

---

## 11. Modeling Plan

### 11.1 Data split (time-based)

| Set | Fiscal years | Estimated rows | Purpose |
|---|---|---|---|
| Train | FY2021–2024 | ~216K | Model training + variance group label computation |
| Validation | FY2025 | ~62K | Hyperparameter tuning |
| Test | FY2026 | ~24K | Final performance reporting |

Time-based split rationale:
- Matches real-world use case (predict future from past)
- Prevents temporal leakage
- Variance group labels are naturally computed from Train data only
- Tests model robustness to year-over-year policy changes

### 11.2 Stage 1: Variance group classification (Multiclass Logistic Regression)

- **Target**: variance_group ∈ {High, Medium, Low}
- **Features**: employer structural features only (no NAICS) — see Section 10.5
- **Config**: multi_class='multinomial', solver='lbfgs', C=1.0, max_iter=1000, StandardScaler
- **Evaluation**: accuracy, macro F1, confusion matrix, classification report
- **Interpretation**: per-class coefficient analysis — which features drive group separation
- **Key output for Stage 2**: `predict_proba` on Train, Validation, and Test sets → three columns: P(High), P(Medium), P(Low)

**Important — leakage prevention for stacked features:**
Stage 1 predicted probabilities used as Stage 2 inputs on the Train set must be generated via cross-validated out-of-fold predictions (`cross_val_predict` with `method='predict_proba'`). Using in-sample predictions would leak the target. Validation and Test probabilities use the final fitted model directly.

### 11.3 Stage 2: Approval rate prediction (XGBoost Regressor)

#### 11.3a Baseline — Raw features only

- **Target**: approval_rate (continuous, 0–1)
- **Features**: raw feature set (log_petitions, state_encoded, fiscal_year)
- **Evaluation**: RMSE, MAE, R²
- **Purpose**: establish baseline

#### 11.3b Comparison — Engineered features

- **Features**: raw + initial_share, continuation_share, denial_ratio, industry_mean_rate, industry_std
- **Config**: n_estimators=300, max_depth=6, learning_rate=0.05
- **Evaluation**: RMSE, MAE, R²
- **Purpose**: test whether hand-crafted features improve prediction

#### 11.3c Advanced — Stacked features (with Stage 1 probabilities)

- **Features**: engineered features + P(High), P(Medium), P(Low) from Stage 1
- **Config**: n_estimators=300, max_depth=6, learning_rate=0.05
- **Tuning**: learning_rate, max_depth, subsample, colsample_bytree on Validation set
- **Evaluation**: RMSE, MAE, R²
- **Key comparison**: does adding Stage 1 classification probabilities improve R² over engineered features alone?
- **Explainability**: SHAP summary plot — do the probability features rank highly?

This three-way comparison (raw → engineered → stacked) tests whether each layer of feature engineering adds incremental predictive value.

---

## 12. Evaluation Framework

### 12.1 Classification metrics

| Metric | Purpose | Target |
|---|---|---|
| Accuracy | Overall correctness | Meaningful improvement over baseline |
| Macro F1 | Class-balanced performance | > 0.50 (random = 0.33 for 3-class) |
| Per-class Precision/Recall | Identify which groups are confused | High ↔ Low confusion minimized |
| Confusion Matrix | Error pattern visualization | Published for all 3 models |
| Cross-validation std | Model stability | < 0.05 on F1 across folds |

### 12.2 Regression metrics

| Metric | Purpose | Target |
|---|---|---|
| RMSE | Prediction error magnitude | Lower than baseline |
| MAE | Average absolute error | Interpretable in approval-rate units |
| R² | Variance explained | > 0 (baseline comparison) |
| Residual analysis | Systematic error patterns | No industry-clustered residuals |

### 12.3 Cross-stage comparison

| Comparison | What it tests |
|---|---|
| Stage 1 F1 vs. random baseline (0.33) | Do structural features carry any classification signal? |
| Stage 2 raw vs. engineered features | Does hand-crafted feature engineering improve approval_rate prediction? |
| Stage 2 engineered vs. stacked features | Do Stage 1 predicted probabilities add incremental signal beyond engineered features? |
| Stage 1 coefficient signs vs. Stage 2 SHAP directions | Are the two stages learning consistent patterns? |

### 12.4 Outcome scenarios

#### Success scenario (F1 > 0.50)

Employer structural features serve as a proxy for industry-level variance. Feature importance reveals which characteristics (scale, filing composition, geography) drive group separation. Actionable insight for prospective students.

#### Partial success (F1 0.40–0.50)

High vs. Low groups are separable but Medium is confused. Simplify to 2-class (High vs. Low) and re-evaluate.

#### Failure scenario (F1 ≈ 0.33)

Structural features alone cannot predict variance group — variance is an intrinsic industry property not recoverable from employer observables. **This is still a valid finding.** Reframe deliverable as EDA-driven variance analysis insight. Stage 2 regression may still succeed independently using engineered features without the stacked probabilities.

---

## 13. Folder / Repository Structure

```
h1b-sponsorship-analytics/
│
├── data/
│   ├── raw/                          # Original CSV/TSV files (gitignored)
│   └── processed/                    # Cleaned, merged datasets
│
├── notebooks/
│   ├── 01_data_audit_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_logistic_regression.ipynb    # Stage 1: multiclass classification
│   ├── 05_xgboost_regressor.ipynb      # Stage 2: raw → engineered → stacked
│   └── 06_evaluation_comparison.ipynb  # Cross-stage comparison + final insights
│
├── src/
│   ├── data/
│   │   ├── load.py                   # Multi-file loading with encoding detection
│   │   └── clean.py                  # Column standardization, merging, dedup
│   ├── features/
│   │   ├── engineer.py               # Derived variables, variance groups
│   │   └── encode.py                 # Target encoding, scaling
│   ├── models/
│   │   ├── stage1_classify.py        # Multiclass Logistic Regression + predict_proba
│   │   └── stage2_regress.py         # XGBoost Regressor (raw / engineered / stacked)
│   └── visualization/
│       ├── eda_plots.py              # EDA chart generation
│       └── model_plots.py           # Confusion matrices, feature importance, SHAP
│
├── models/                           # Saved model artifacts (.pkl, .json)
│
├── reports/
│   ├── figures/                      # All generated plots
│   └── findings.md                   # Written analysis summary
│
├── slides/                           # Symposium presentation materials
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## 14. Milestones by Phase

| Phase | Duration | Tasks | Deliverables |
|---|---|---|---|
| **Phase 1** — Data Audit + Cleaning | 1 day | Load 6 files, unify schema, merge, clean, validate | `h1b_merged_clean.csv`, data audit report |
| **Phase 2** — EDA | 1–2 days | Full EDA per Section 9, re-validate all 5 hypotheses, identify variance group boundaries | 15+ charts, hypothesis validation table, EDA notebook |
| **Phase 3** — Feature Engineering | 0.5 day | Build all derived features, compute variance groups on Train, split data | Feature-engineered dataset, train/val/test splits |
| **Phase 4** — Stage 1: Logistic Regression | 0.5 day | Multiclass LR, coefficient interpretation, generate `predict_proba` for all sets (OOF for Train) | Confusion matrix, classification report, coefficient chart, probability columns |
| **Phase 5** — Stage 2: XGBoost Regressor | 1 day | Three-way comparison (raw → engineered → stacked), tuning, SHAP | RMSE/MAE/R² comparison table, SHAP plot |
| **Phase 6** — Evaluation + Packaging | 1 day | Cross-stage comparison, findings report, README, slides | Final evaluation notebook, findings.md, README, slides |

**Total estimated time: 5–6 days**

---

## 15. Deliverables

| # | Deliverable | Format | Description |
|---|---|---|---|
| D1 | Cleaned merged dataset | CSV | FY2021–2026 unified, ~302K rows with variance group labels |
| D2 | EDA notebook | .ipynb | 15+ visualizations, hypothesis re-validation, group boundary analysis |
| D3 | Feature engineering notebook | .ipynb | All derived variables, encoding, split |
| D4 | Stage 1: Logistic Regression notebook | .ipynb | Multiclass classifier, coefficients, predicted probabilities |
| D5 | Stage 2: XGBoost Regressor notebook | .ipynb | Three-way comparison: raw → engineered → stacked |
| D6 | Evaluation notebook | .ipynb | Cross-stage comparison, final insights |
| D7 | Findings report | Markdown | Written analysis with key conclusions |
| D8 | README | Markdown | Project overview, setup, results summary |
| D9 | Symposium slides | PDF/PPTX | Visual presentation of methodology and findings |
| D10 | requirements.txt | Text | Reproducible environment |

---

## 16. Risks and Mitigation

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Class imbalance: High-variance industries have few employers relative to Low | Medium | High | SMOTE oversampling; or simplify to 2-class (High vs. Low) |
| R2 | Variance group boundaries are arbitrary | Medium | Medium | Validate with std histogram; sensitivity analysis (shift boundaries ±0.02) |
| R3 | State target encoding leaks information | Medium | Medium | Compute strictly within K-fold; compare with State OHE as sanity check |
| R4 | Structural features have no predictive power (F1 ≈ 0.33) | Medium | High | Apply failure scenario (Section 12.4): reframe as EDA insight; Stage 2 stacked features degrade to engineered-only comparison |
| R5 | FY2026 test set is small (~24K) and possibly partial year | Low | Medium | Report on both FY2025 and FY2026; note FY2026 limitations |
| R6 | FY2023 has anomalously fewer rows (~33K vs. ~60K) | Low | Low | Investigate in EDA; document but do not exclude |
| R7 | Overfitting on high-cardinality State feature (50 levels) | Medium | Medium | Use target encoding (not OHE) as default; regularize; monitor val vs. train gap |
| R8 | Stage 1 predicted probabilities leak target signal into Stage 2 Train set | Medium | High | Use `cross_val_predict(method='predict_proba')` for Train set OOF predictions; never use in-sample predict_proba |

---

## 17. GitHub Portfolio Positioning

### Target audience

- Data science / analytics recruiters
- Hiring managers reviewing internship applications
- Technical interviewers assessing analytical thinking

### What this project demonstrates

| Skill | Evidence |
|---|---|
| Problem reframing | Binary classification failed (AUC 0.581) → variance-group reframing |
| Feature engineering | 12+ derived features from 4 raw approval/denial columns |
| Statistical thinking | Variance analysis, correlation testing, distribution comparison |
| Model comparison | Two-stage sequential pipeline (classification → regression stacking) |
| Data integration | 6 files, 2 encodings, 2 schemas → unified dataset |
| Intellectual honesty | Pre-registered failure scenario; no cherry-picked results |
| Communication | Written findings, visual narrative, symposium presentation |

### Differentiation from typical H-1B projects

Most H-1B analysis projects on GitHub compute approval rates by industry or employer and stop there. This project goes further by:

1. Identifying that average rates are misleading (post-lottery concentration)
2. Introducing within-industry variance as a novel analytical dimension
3. Testing whether structural features proxy for this variance
4. Providing a decision framework for prospective students

---

## 18. README Recommendations

### Structure

```markdown
# H-1B Sponsorship Analytics (2021–2026)

## Overview
[1-paragraph project summary]

## Key finding
[1-sentence headline result with supporting metric]

## Dataset
[Source, size, time range, unit of analysis]

## Methodology
[Pipeline diagram or bullet summary]

## Results
[Summary table: model / metric / result]

## Repository structure
[Tree diagram]

## Setup
[pip install, data download instructions]

## Notebooks
[Numbered list with 1-line descriptions]

## Limitations
[Honest caveats]

## Author
[Name, university, contact]
```

### Tone

- Lead with the finding, not the method
- Use numbers (e.g., "AUC improved from 0.58 to 0.72") not adjectives ("significantly improved")
- Acknowledge what did not work — this builds credibility

---

## 19. Final Presentation Narrative

### Symposium story arc (5–7 minutes)

**Slide 1 — Hook**: "97.6% of H-1B petitions are approved. So why does it matter which employer sponsors you?"

**Slide 2 — The problem with averages**: Show industry approval rates clustered at 95–98%. Looks like it doesn't matter.

**Slide 3 — The variance reveal**: Show Plot A (within-industry std). Transport vs. Food Services — 10x difference. Same average, completely different employer experience.

**Slide 4 — The modeling question**: "Can we predict which variance group an employer belongs to without knowing the industry?"

**Slide 5 — Stage 1 results**: Logistic Regression confusion matrix. Coefficient chart. What the model learned (or didn't) about variance groups.

**Slide 6 — Stage 2 results**: Three-bar comparison (raw → engineered → stacked R²). Did the classification probabilities improve prediction? SHAP highlight.

**Slide 7 — So what?**: Practical guidance for students. Industries where employer choice matters most. Industries where it doesn't.

---

## 20. Future Expansion Ideas

| Idea | Description | Data needed |
|---|---|---|
| Sub-industry analysis | Use 4-digit NAICS for finer variance grouping | NAICS crosswalk tables |
| Temporal variance tracking | Do variance groups change over time? | Already available (multi-year data) |
| PERM linkage | Which industries sponsor H-1B but rarely sponsor for permanent residency? | DOL PERM OFLC data |
| LCA wage analysis | Do high-variance industries also show high wage dispersion? | DOL LCA Disclosure Data |
| Employer persistence modeling | Predict whether an employer will continue sponsoring next year | Multi-year employer matching |
| Interactive dashboard | Web app for students to explore industry/employer approval patterns | Streamlit or Dash |
| NLP on employer names | Cluster employers by name patterns (e.g., consulting firms vs. direct employers) | Employer name text |

---

*Document finalized: April 13, 2026*
*UC Berkeley DSS DeCal — Spring 2026 D100 Speedrun*
