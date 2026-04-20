# Dual-Track Modeling Summary

## Overview

The project is now organized around two parallel modeling tracks built on the same engineered dataset and the same time-based split:

- Train = 2021-2024
- Validation = 2025
- Test = 2026

This replaces the earlier multiclass-only focus with a cleaner separation between:

- **Track A:** "Who is risky?"
- **Track B:** "What approval rate is expected?"

That structure is stronger because the two questions have different statistical shapes and different business uses. High-risk detection is a rare-event classification problem, while approval-rate estimation is a continuous prediction problem. Forcing both into one multiclass framework created unstable tradeoffs between class balance and accuracy.

## Track A: Binary Logistic Regression

Notebook: [06_binary_logistic.ipynb](/C:/Users/gwanh/OneDrive/Vibe%20Coding%20Practice/Data198%20Decal%20Project/notebooks/06_binary_logistic.ipynb:1)

Target:

- `1` = `approval_risk_tier == "High"`
- `0` = all other rows

Validation results:

- Runtime: `1506.64s`
- Best parameters: `C=0.01`, `penalty='l2'`, `class_weight='balanced'`, `threshold=0.45`
- Accuracy: `0.5237`
- Recall: `0.6650`
- Precision: `0.1014`
- F1: `0.1759`
- ROC-AUC: `0.6130`
- PR-AUC: `0.1041`

Confusion matrix:

```text
                 pred_non_high  pred_high
actual_non_high          27930      26625
actual_high               1513       3003
```

Interpretation:

Track A is intentionally recall-heavy. It is useful for screening because it captures about two-thirds of High-risk rows on validation, but it does so with many false positives. The strongest positive coefficients are `log_petitions_sq` and `region_group_Territory`, while the strongest negative coefficients include `log_petitions`, `log_petitions_x_initial_share`, and `region_group_Midwest`. In practice, this model is better suited for flagging candidates for closer review than for high-confidence positive classification.

## Track B: XGBoost Regressor

Notebook: [07_xgboost_regressor.ipynb](/C:/Users/gwanh/OneDrive/Vibe%20Coding%20Practice/Data198%20Decal%20Project/notebooks/07_xgboost_regressor.ipynb:1)

Target:

- continuous `approval_rate`

Validation results:

- Runtime: `76.22s`
- Best parameters: `n_estimators=200`, `max_depth=5`, `learning_rate=0.1`, `subsample=1.0`, `colsample_bytree=0.8`, `min_child_weight=5`
- RMSE: `0.0541`
- MAE: `0.0151`
- R²: `0.8925`

Top feature importance:

- `initial_share`
- `log_petitions_x_initial_share`
- `continuation_share`
- `fiscal_year_x_continuation_share`
- `log_petitions_x_continuation_share`

Interpretation:

Track B performs strongly on the continuous target. Most predictive power comes from filing composition features rather than geography or industry aggregates. That matches the dataset structure: employer approval outcomes are highly concentrated overall, so the model benefits most from the parts of the filing mix that separate near-perfect approval rows from the smaller set of less favorable outcomes.

## Why The Dual-Track Structure Is Stronger

The old multiclass-only approach mixed two distinct objectives:

- identifying the relatively rare High-risk group
- explaining expected approval performance on a continuous scale

That produced unstable model selection. Some classifiers improved accuracy by collapsing toward the majority class, while others improved High recall by overpredicting the minority class.

The dual-track structure is stronger for three reasons:

1. **Task alignment**  
   Binary Logistic Regression is a more natural model for High-risk detection than a three-class classifier with a weakly separable minority class.

2. **Metric alignment**  
   Track A can optimize recall, F1, ROC-AUC, and PR-AUC for screening. Track B can optimize RMSE, MAE, and R² for continuous forecasting.

3. **Clearer business use**  
   Track A answers "who should I worry about?" while Track B answers "what approval rate should I expect?" Those are complementary decisions, not one forced target.

## Current Recommendation

- Use **Track A** when the priority is broad High-risk detection and missed risky employers are more costly than false positives.
- Use **Track B** when the priority is estimating expected approval performance for benchmarking, planning, or ranking employers.

This is the preferred structure going forward. The project should stop further tuning of the old multiclass classifier unless there is a specific reason to preserve it as a historical baseline.
