# CTR & CVR Prediction — Iteration 1: EDA & Baseline Modeling

**Author:** Animesh Sahoo
**Date:** May 24, 2026
**Version:** Iteration 1

---

## Executive Summary

This document covers the first iteration of a two-stage Click-Through Rate (CTR) and Conversion Rate (CVR) prediction system. The scope of this iteration is exploratory data analysis, baseline feature engineering, and initial LightGBM model training.

---

## 1. EDA Summary

Key findings from exploratory analysis:

- **One impression per session** — simplifies modeling; no within-session ranking required.
- **Highest-CTR placement signals:** full-screen format (6.25% CTR), Thank You page (3.47% CTR), and Essential widget type.
- **Category and brand alignment** — category match and same-brand signals both show positive engagement lift.
- **User value signals** — higher lifetime value (LTV) users and discount shoppers click more frequently.
- **Temporal patterns** — peak CTR occurs during early morning UTC hours and on weekends.

---

## 2. Feature Engineering

31 features were used across six categories:

| Category | Features |
|----------|----------|
| **Contextual / Session** | Page type, widget type, widget version, brand display placement, operating system class, full-screen flag |
| **User** | Log-scaled LTV and AOV, number of purchases, LTV per purchase, discount shopper flag, subscription flag, refund flag, user metadata presence flag |
| **Brand & Publisher** | Category match, same-brand indicator, brand and publisher exposure frequency, brand popularity score |
| **Temporal** | Hour of day (cyclic sine/cosine encoding), day of week, weekend flag |
| **Interaction** | Thank You × category match, widget × page type, placement × widget, page × placement |
| **Text / Other** | Advertiser description length, number of taxonomy tags |

---

## 3. Modeling Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Model type | LightGBM (two separate models) | Strong performance on tabular data with high-cardinality categoricals |
| Split strategy | Time-based 80/20 split | Realistic simulation of production; prevents temporal leakage |
| Objective | Binary classification | Standard formulation for CTR and CVR |
| Imbalance handling | `scale_pos_weight` | Severe class imbalance in both click and conversion labels |
| Primary metric | PR-AUC | Most appropriate for heavily imbalanced positive labels |
| Secondary metrics | ROC-AUC, Log Loss, Brier Score, Lift @ Top 10% | Comprehensive ranking and calibration evaluation |

---

## 4. Results

### CTR Model

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.6967 |
| PR-AUC | 0.0569 |
| Log Loss | 0.4377 |
| Brier Score | 0.1513 |
| Lift @ Top 10% | **2.49×** |

**Calibration note:** Mean predicted CTR = 0.286 vs. actual CTR = 0.027 — the model significantly over-predicts click probability. Calibration is required before the output can be used in revenue calculations.

### CVR Model

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.6518 |
| PR-AUC | 0.0619 |
| Log Loss | 0.1792 |
| Brier Score | 0.0407 |

### Overall Assessment

Reasonable baseline performance given the difficulty of post-purchase ad prediction. The top-decile lift of 2.49× for CTR confirms the model has meaningful ranking ability. The primary gap is CTR calibration — the model's raw probabilities are not suitable for downstream revenue estimation without correction, which is prioritized in Iteration 2.
