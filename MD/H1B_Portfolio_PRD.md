# H-1B Sponsorship Analytics: Multi-Year Machine Learning Project (2021-2026)

## Product Requirements Document v3.1

---

## 1. Executive Summary

This project analyzes six years of USCIS H-1B Employer Data Hub files (FY2021-2026) to understand structural patterns in post-lottery H-1B sponsorship behavior and to build a two-stage predictive pipeline for employer-level approval outcomes.

Completed work has established a clean project foundation:

- **Phase 1 complete**: raw files were loaded, schema differences were resolved, duplicates were removed, and a cleaned merged dataset was saved.
- **Phase 2 complete**: EDA confirmed that post-lottery approval rates are highly concentrated overall, identified meaningful year-level anomalies in FY2023 and FY2026, and showed that industry mean approval rate and industry-level dispersion are strongly coupled rather than independent.
- **Phase 3 complete**: employer-level features were created, train-only industry aggregates were computed, and an **Approval Risk Tier** target was built from industry mean approval rate and industry standard deviation.

The current planned modeling workflow is:

1. **Stage 1: Multiclass Logistic Regression**
   Predict an employer's **Approval Risk Tier** using clean structural employer features only.
2. **Stage 2: XGBoost Classifier**
   Predict **Approval Risk Tier** using the same time-based split, as a stronger nonlinear multiclass comparison against the official Logistic Regression baseline.

---

## 2. Project Objective

Build a professional end-to-end analytics and machine learning portfolio project that:

- investigates H-1B sponsorship patterns across industries, geographies, and employers
- uses completed EDA to redesign the target when the original framing is contradicted by evidence
- engineers interpretable structural features from employer-year petition outcomes
- compares interpretable classification with higher-capacity regression
- produces reproducible, GitHub-ready datasets, notebooks, and documentation

---

## 3. Current Problem Framing

### 3.1 Why the original framing changed

The original design proposed a pure variance-group target based on industry approval-rate dispersion alone.

Completed EDA showed that this was not well aligned with the cleaned full-period dataset:

- overall weighted approval rate is very high
- employer-level approval rates are heavily concentrated at `1.0`
- industry mean approval rate and industry standard deviation are strongly negatively correlated

As a result, the project now uses **Approval Risk Tier**, a target built jointly from industry mean approval rate and industry approval-rate dispersion.

### 3.2 Current modeling question

> Can employer structural characteristics predict the **Approval Risk Tier** of the industry an employer belongs to, without directly using NAICS or target-derived features?

This preserves the original two-stage workflow while making the target consistent with the observed data.

---

## 4. Implemented Findings From Phase 2 EDA

These are completed findings, not hypotheses.

| Finding | Result | Implication |
|---|---|---|
| Approval outcomes are highly concentrated overall | Overall weighted approval rate = **0.9750** | Continuous approval-rate prediction remains meaningful, but naive classification targets are weak |
| Employer-level approval is concentrated near 1.0 | Employer-year mean approval rate = **0.9631**, median = **1.0000**, full-approval share = **0.9109** | Stage 1 should target structural risk rather than a simple approval threshold |
| FY2023 is anomalously small | **33,252** cleaned rows | Year comparisons require caution |
| FY2023 has unusual geography missingness | Missing state rate = **7.44%** | Geography features need explicit missingness handling |
| FY2026 is likely partial-year | **24,355** cleaned rows and much lower total case volume | Keep as test set with explicit limitation |
| Industry mean and dispersion are tightly coupled | Strong negative relationship between industry mean approval rate and std | Pure variance-group target is not appropriate |
| Petition volume is highly concentrated | NAICS **54** dominates total cases | Industry imbalance matters for interpretation and modeling |

---

## 5. Dataset Description

### 5.1 Raw source files

| File | Fiscal year | Raw rows | Observed format |
|---|---|---:|---|
| H1B Employer Data 2021.csv | 2021 | 60,806 | legacy CSV |
| H1B Employer Data 2022.csv | 2022 | 59,983 | legacy CSV |
| H1B Employer Data 2023.csv | 2023 | 33,332 | legacy CSV |
| H1B Employer Data 2024.csv | 2024 | 61,824 | expanded UTF-16 tab-delimited |
| H1B Employer Data 2025.csv | 2025 | 62,324 | expanded UTF-16 tab-delimited |
| H1B Employer Data 2026.csv | 2026 | 24,362 | expanded UTF-16 tab-delimited |

### 5.2 Cleaning outcomes

| Metric | Value |
|---|---:|
| Total raw rows loaded | 302,631 |
| Exact duplicates removed | 3,165 |
| Zero-case rows removed | 0 |
| Final cleaned rows | 299,466 |

### 5.3 Unified cleaned schema

| Column | Type | Description |
|---|---|---|
| fiscal_year | int | 2021-2026 |
| employer_name | str | Petitioner name |
| naics | int | 2-digit NAICS industry code |
| state | str | Petitioner state |
| city | str | Petitioner city |
| zip | str | Petitioner ZIP code |
| initial_approval | int | Initial petition approvals |
| initial_denial | int | Initial petition denials |
| continuing_approval | int | Continuing petition approvals |
| continuing_denial | int | Continuing petition denials |

---

## 6. Known Data Anomalies and Limitations

| Issue | Observed reality | Impact | Mitigation |
|---|---|---|---|
| Post-lottery data only | Approval rates are inflated relative to the full H-1B process | Cannot study lottery-stage risk | Frame all findings as post-lottery only |
| FY2023 low row count | 33,252 rows, well below surrounding years | May reflect reporting or coverage anomaly | Keep in train set, but document anomaly clearly |
| FY2023 missing geography spike | Missing state rate = 7.44% | Geography features are noisier in 2023 | Include `missing_state_flag` |
| FY2026 low volume | 24,355 rows and much lower total cases | Likely partial-year test data | Use as test set with explicit limitations |
| Missing NAICS values | 6,582 cleaned rows | Industry-derived features and Approval Risk Tier cannot be mapped for those rows | Keep rows, add `missing_naics_flag`, leave industry-derived fields null |
| 2-digit NAICS only | Broad sectors collapse heterogeneous sub-sectors | Limits industry precision | Acknowledge as structural limitation |
| Employer-year unit of analysis | Not applicant-level data | Cannot track individuals across time | Keep conclusions at employer/industry level |

---

## 7. Current Phase Status

### Phase 1: Data Audit + Cleaning
**Status: Complete**

Outputs:

- `data/processed/h1b_merged_clean.csv`
- `reports/phase1_data_audit.md`

### Phase 2: EDA
**Status: Complete**

Output:

- `notebooks/02_eda.ipynb`

### Phase 3: Feature Engineering
**Status: Complete**

Outputs:

- `notebooks/03_feature_engineering.ipynb`
- `data/processed/h1b_engineered_features.csv`

### Phase 4: Stage 1 Classification
**Status: Complete**

Official final Phase 4 model:

- Multinomial Logistic Regression
- Validation accuracy = **0.5012**
- Validation macro F1 = **0.4006**
- High-tier recall = **0.2004**

Model selection decision:

- This earlier baseline Logistic Regression is the **official final Phase 4 model**
- A later optimized accuracy-focused Logistic Regression reached **0.5559** validation accuracy, but it collapsed heavily into the majority `Medium` class, drove `High` recall to **0.0000**, and materially degraded macro F1
- The optimized run is retained as an **experimental variant**, not the official baseline, because it improved raw accuracy at the cost of class balance and interpretability

### Phase 5: Stage 2 Classification
**Status: Prepared, not yet trained**

### Phase 6: Evaluation + Packaging
**Status: Not started**

---

## 8. Implemented Feature Engineering

### 8.1 Employer-level features

These features are implemented in Phase 3.

| Feature | Formula | Purpose |
|---|---|---|
| total_approvals | initial_approval + continuing_approval | Total approved petitions |
| total_denials | initial_denial + continuing_denial | Total denied petitions |
| total_cases | total_approvals + total_denials | Total petition volume |
| approval_rate | total_approvals / total_cases | Employer approval rate |
| denial_ratio | total_denials / total_cases | Denial intensity |
| log_petitions | log(total_cases + 1) | Scale-normalized petition volume |
| initial_share | initial_approval / total_approvals, else 0 if total_approvals = 0 | Filing composition |
| continuation_share | continuing_approval / total_approvals, else 0 if total_approvals = 0 | Filing composition |
| missing_state_flag | 1 if state is missing else 0 | Geography missingness indicator |
| missing_naics_flag | 1 if naics is missing else 0 | Industry missingness indicator |

### 8.2 Train-only industry aggregates

Computed using **train years only: FY2021-FY2024**.

| Feature | Formula | Purpose |
|---|---|---|
| industry_mean_rate | Mean employer approval rate within NAICS | Industry approval level |
| industry_std | Std of employer approval rate within NAICS | Industry dispersion |
| industry_var | industry_std^2 | Dispersion magnitude |
| industry_cv | industry_std / industry_mean_rate | Normalized dispersion |
| industry_employer_count | Count of train employer-year rows within NAICS | Industry sample size |
| industry_total_cases | Sum of total_cases within NAICS | Industry petition volume |

### 8.3 Implemented target: Approval Risk Tier

The current classification target is **Approval Risk Tier**, not variance-group.

Construction method used in Phase 3:

1. compute `industry_mean_rate` and `industry_std` on train years only
2. standardize both variables
3. build composite risk score
   - higher `industry_std` increases risk
   - lower `industry_mean_rate` increases risk
4. split the score into terciles:
   - `Low`
   - `Medium`
   - `High`

Each row inherits the tier of its train-built NAICS mapping.

### 8.4 Current tier distribution

| Split | Low | Medium | High | Null |
|---|---:|---:|---:|---:|
| Train | 77,121 | 116,749 | 16,434 | 2,543 |
| Validation | 21,810 | 32,745 | 4,516 | 3,193 |
| Test | 8,102 | 13,714 | 1,693 | 846 |

Null tiers are expected for rows with missing or unmapped NAICS.

---

## 9. Leakage-Control Methodology

Leakage control is an explicit requirement of the current pipeline.

### 9.1 Time-based split

| Split | Fiscal years | Purpose |
|---|---|---|
| Train | 2021-2024 | Build aggregates and fit models |
| Validation | 2025 | Tune and compare models |
| Test | 2026 | Final held-out reporting |

### 9.2 Industry aggregate leakage control

All industry-derived features are computed from **train years only** and then merged into validation and test data using NAICS as a lookup key.

Validation and test rows do **not** contribute to:

- `industry_mean_rate`
- `industry_std`
- `industry_var`
- `industry_cv`
- `industry_employer_count`
- `industry_total_cases`
- `approval_risk_score`
- `approval_risk_tier`

### 9.3 Stage 1 -> Stage 2 stacking control

When Stage 1 is trained:

- train-set `predict_proba` values used in Stage 2 must be generated with **out-of-fold predictions**
- validation and test probabilities can be generated from the final fitted Stage 1 model
- in-sample Stage 1 probabilities must not be used as Stage 2 train features

### 9.4 Missing-NAICS handling

Rows with missing NAICS retain null industry-derived fields and null Approval Risk Tier.
These rows are kept rather than dropped so downstream handling remains explicit.

---

## 10. Stage 1 Classification Plan

### 10.1 Target

`approval_risk_tier` in `{Low, Medium, High}`

### 10.2 Clean structural feature set

Stage 1 should use the following clean structural features only:

| Feature | Type | Note |
|---|---|---|
| log_petitions | Continuous | Employer scale proxy |
| initial_share | Continuous | Filing composition |
| continuation_share | Continuous | Filing composition |
| missing_state_flag | Binary | Geographic missingness indicator |
| missing_naics_flag | Binary | Industry missingness indicator |
| fiscal_year | Integer | Time signal |
| state_encoded | Continuous | Encoded state feature |

### 10.3 Explicit exclusions

The following must be excluded from Stage 1 because they are target-derived, target-adjacent, or would create leakage:

- `approval_rate`
- `denial_ratio`
- `industry_mean_rate`
- `industry_std`
- `industry_var`
- `industry_cv`
- `approval_risk_score`
- `approval_risk_tier`
- raw `naics`

### 10.4 Model configuration

Planned baseline configuration:

- multinomial Logistic Regression
- `solver='lbfgs'`
- `max_iter=1000`
- numeric scaling before fitting

### 10.5 Planned outputs

- class predictions for validation and test
- `predict_proba` outputs for Low / Medium / High
- confusion matrix
- macro F1 and per-class metrics
- coefficient interpretation

Note:
Phase 4 preparation may include notebook scaffolding and feature-pipeline setup, but no model fitting should occur until explicitly approved.

---

## 11. Stage 2 Classification Plan

**Status: prepared, not yet trained**

Model:
XGBoost Classifier

Target:
`approval_risk_tier`

Split:

- Train = 2021-2024
- Validation = 2025
- Test = 2026

Purpose:

- provide a nonlinear multiclass comparison against the official Stage 1 Logistic Regression baseline
- test whether tree-based classification can improve class separation without changing the time-based evaluation design

Important:

- Phase 5 has not been trained yet
- no XGBoost model results should be treated as official until Phase 5 execution is explicitly requested

---

## 12. Evaluation Plan

### Stage 1

- accuracy
- macro F1
- per-class precision and recall
- confusion matrix
- cross-validation stability

### Stage 2

- accuracy
- macro F1
- per-class precision and recall
- confusion matrix
- feature importance review

### Cross-stage questions

- Is Approval Risk Tier learnable from employer structure without direct NAICS input?
- Does XGBoost materially improve multiclass separation over the official Logistic Regression baseline?
- Does a higher-accuracy model preserve meaningful recall for `High` risk rather than collapsing into the majority class?

---

## 13. Repository Structure

```text
data/
  raw/
  processed/
    h1b_merged_clean.csv
    h1b_engineered_features.csv
notebooks/
  02_eda.ipynb
  03_feature_engineering.ipynb
  04_logistic_regression.ipynb
src/
  data/
    load.py
    clean.py
reports/
  phase1_data_audit.md
  figures/
models/
slides/
README.md
requirements.txt
.gitignore
```

Planned notebooks not yet completed:

- `05_xgboost_classifier.ipynb`
- `06_evaluation_comparison.ipynb`

---

## 14. Portfolio Positioning

This project now demonstrates:

- practical multi-file data integration
- schema reconciliation across changing public data formats
- careful leakage control
- evidence-driven target redesign
- honest treatment of imperfect public data
- a sequential ML pipeline grounded in completed EDA rather than prior assumptions

The strongest narrative is:

1. approval rates are highly concentrated post-lottery
2. industry mean and dispersion are coupled
3. the target was redesigned into Approval Risk Tier
4. the Stage 1 model uses only clean structural employer features
5. Stage 2 will test whether a nonlinear classifier improves tier prediction without sacrificing the minority `High` class

---

*PRD v3.1 revised to match completed Phases 1-3 and the approved Stage 1 feature specification as of April 19, 2026.*
