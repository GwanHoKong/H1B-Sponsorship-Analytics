# Phase 4 Model Selection

## Official Final Model

The official final Phase 4 model is the earlier baseline multinomial Logistic Regression.

Validation results:

- Accuracy: `0.5012`
- Macro F1: `0.4006`
- High-tier recall: `0.2004`

## Why It Was Selected

This model is adopted as the official Phase 4 baseline because it preserves more honest multiclass behavior, especially for the minority `High` risk tier.

It is not the highest-accuracy run, but it is the better portfolio and modeling baseline because:

- it retains nonzero recall for `High`
- it is more balanced across classes
- it better reflects the real tradeoff between accuracy and minority-class recovery
- it provides a clearer benchmark for Phase 5

## Experimental Accuracy-Focused Variant

A later optimized Logistic Regression reached validation accuracy `0.5559`, improving on the 50.1% baseline.

However, it is **not** the official final Phase 4 model because:

- it collapsed heavily into the majority `Medium` class
- `High` recall dropped to `0.0000`
- macro F1 fell to `0.2814`

This run is retained as an experimental accuracy-focused variant only.

## Phase 5 Implication

Phase 5 should compare multiclass XGBoost Classifier results against the official final Logistic Regression baseline:

- Accuracy: `0.5012`
- Macro F1: `0.4006`
- High recall: `0.2004`
