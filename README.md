# H1B Sponsorship Analytics

An end-to-end analytics and machine learning project using USCIS H-1B Employer Data Hub records from FY2021-FY2026 to study employer sponsorship patterns, model approval risk, and estimate expected approval rates.

## Portfolio Connection

This repository is the **research and modeling engine** behind [VisaPath Analytics](https://github.com/GwanHoKong/VisaPath-Analytics), a full-stack visa planning app for international students.

Together, the two projects show the full path from data science to product deployment:

1. **H1B Sponsorship Analytics:** cleans USCIS employer data, performs EDA, engineers leakage-controlled features, and validates sponsorship risk and approval-rate models.
2. **VisaPath Analytics:** turns those model artifacts into a user-facing product with visa guidance, timelines, company recommendations, and H-1B sponsorship analytics.

## Project Goal

This project asks two related questions:

1. Which employers or industries should be flagged for higher post-lottery H-1B approval risk?
2. What approval rate should be expected for an employer-year record based on structural filing features?

The final modeling design uses a dual-track approach:

- **Track A:** binary High-risk screening with Logistic Regression.
- **Track B:** continuous approval-rate prediction with XGBoost Regression.

This structure is more stable than forcing both tasks into one multiclass classifier because High-risk detection is a rare-event classification problem, while approval-rate estimation is a continuous prediction problem.

## Repository Structure

```text
H1B-Sponsorship-Analytics/
  data/
    raw/                         # Local USCIS source files, ignored by git
    processed/                   # Cleaned and feature-engineered datasets
  notebooks/                     # EDA, feature engineering, and modeling notebooks
  reports/                       # Data audit and model-selection summaries
  slides/                        # Presentation deck and visual assets
  src/
    data/
      load.py                    # Raw file loading and schema standardization
      clean.py                   # Cleaning pipeline and audit report generation
  MD/
    H1B_Portfolio_PRD.md          # Project requirements and methodology document
  requirements.txt
```

## Data Pipeline

The project combines six USCIS H-1B Employer Data Hub files:

| Fiscal year | Source format | Rows loaded |
|---|---|---:|
| 2021 | legacy CSV | 60,806 |
| 2022 | legacy CSV | 59,983 |
| 2023 | legacy CSV | 33,332 |
| 2024 | expanded UTF-16 tab-delimited | 61,824 |
| 2025 | expanded UTF-16 tab-delimited | 62,324 |
| 2026 | expanded UTF-16 tab-delimited | 24,362 |

Cleaning results:

- Raw rows loaded: **302,631**
- Exact duplicates removed: **3,165**
- Final cleaned rows: **299,466**
- Cleaned output: `data/processed/h1b_merged_clean.csv`
- Engineered modeling output: `data/processed/h1b_engineered_features.csv`

## Key EDA Findings

- Post-lottery H-1B approval outcomes are highly concentrated.
- Overall weighted approval rate is **0.9750**.
- Employer-year median approval rate is **1.0000**.
- About **91.09%** of employer-year rows have full approval.
- FY2023 has unusually low row volume and elevated missing geography.
- FY2026 appears to be partial-year data and is treated as a held-out test period with that limitation.
- Industry mean approval rate and industry approval-rate dispersion are strongly coupled, so a simple variance-only target was not appropriate.

## Feature Engineering

The modeling dataset includes employer-level structural features such as:

- `total_cases`
- `approval_rate`
- `denial_ratio`
- `log_petitions`
- `initial_share`
- `continuation_share`
- `missing_state_flag`
- `missing_naics_flag`

Industry aggregate features are computed using train years only to reduce leakage:

- Train: FY2021-FY2024
- Validation: FY2025
- Test: FY2026

The original target framing was redesigned into **Approval Risk Tier**, which combines industry mean approval rate and industry-level approval-rate dispersion.

## Modeling Results

### Track A: High-risk Screening

Model: Binary Logistic Regression  
Target: `approval_risk_tier == "High"`

Validation results:

| Metric | Value |
|---|---:|
| Accuracy | 0.5237 |
| Recall | 0.6650 |
| Precision | 0.1014 |
| F1 | 0.1759 |
| ROC-AUC | 0.6130 |
| PR-AUC | 0.1041 |

Interpretation: this model is recall-heavy. It catches about two-thirds of High-risk rows, but with many false positives, making it better for screening than final classification.

### Track B: Approval-rate Prediction

Model: XGBoost Regressor  
Target: continuous `approval_rate`

Validation results:

| Metric | Value |
|---|---:|
| RMSE | 0.0541 |
| MAE | 0.0151 |
| R squared | 0.8925 |

Top predictive features:

- `initial_share`
- `log_petitions_x_initial_share`
- `continuation_share`
- `fiscal_year_x_continuation_share`
- `log_petitions_x_continuation_share`

Interpretation: approval-rate prediction performs strongly, with most predictive signal coming from filing composition rather than geography.

## Baseline Multiclass Model

The official Phase 4 multiclass baseline is multinomial Logistic Regression for `approval_risk_tier`.

Validation results:

| Metric | Value |
|---|---:|
| Accuracy | 0.5012 |
| Macro F1 | 0.4006 |
| High-tier recall | 0.2004 |

This baseline is retained because it preserves more honest multiclass behavior than later accuracy-focused variants that collapsed into the majority class.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the six USCIS source files in `data/raw/`, then run:

```bash
python -m src.data.clean
```

This rebuilds:

- `data/processed/h1b_merged_clean.csv`
- `reports/phase1_data_audit.md`

Feature engineering and modeling are documented in the notebooks under `notebooks/`.

## Main Reports

- `reports/phase1_data_audit.md`
- `reports/phase4_model_selection.md`
- `reports/dual_track_summary.md`

## Project Takeaway

The strongest final framing is not a single all-purpose classifier. The project is better represented as a dual-track sponsorship analytics pipeline:

- use binary classification to flag employers or industries for closer High-risk review
- use regression to estimate expected approval performance for benchmarking and ranking
