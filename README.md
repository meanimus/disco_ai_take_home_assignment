# CTR & CVR Prediction — Disco ML Assignment

**Author:** Animesh Sahoo | **Date:** May 24, 2026

Two-stage LightGBM system predicting Click-Through Rate (CTR) and Conversion Rate (CVR) for Disco's post-purchase advertising platform. Both models are trained sequentially: CTR on all impressions, CVR on clicked impressions only, with the calibrated CTR score passed as an input feature to the CVR model.

---

## Table of Contents

1. [Dataset Overview](#dataset-overview)
2. [Key EDA Findings](#key-eda-findings)
3. [Feature Engineering](#feature-engineering)
4. [Modeling Approach](#modeling-approach)
5. [Results — Iteration Comparison](#results--iteration-comparison)
6. [Project Structure](#project-structure)
7. [Notebooks Guide](#notebooks-guide)
8. [How to Run](#how-to-run)
9. [Dependencies](#dependencies)

---

## Dataset Overview

| File | Description | Size |
|------|-------------|------|
| `events_train.csv` | One row per impression session | 471,676 rows, 15 columns |
| `brand_metadata.csv` | Brand and publisher metadata (category, subcategories, description) | 342 brands |
| `user_metadata.csv` | User-level behavioral profile (LTV, AOV, purchase history) | 150,142 users |

**Key structural facts:**
- **1:1 session-to-impression mapping** — each session contains exactly one ad impression. No within-session ranking is required; this is a standard binary classification problem.
- **2,647 impressions (~0.56%) have no user identity**, representing cold-start cases.
- **90 unique brands** advertising across **237 unique publishers**.
- **Severe class imbalance:** CTR ≈ 2.66%, CVR (given click) ≈ 3.41%.

---

## Key EDA Findings
For detailed analysis refer to `/notebooks/eda/eda_data_&_features.ipynb`

### Target Distribution

| Target | Positive Rate |
|--------|--------------|
| CTR (clicks / all impressions) | 2.66% |
| CVR (conversions / clicks) | 3.41% |

### Strongest Contextual Signals

| Feature | Observation |
|---------|-------------|
| `BRAND_DISPLAY_PLACEMENT = FULLSCREEN` | CTR 6.25% — highest of any placement |
| `PAGE_TYPE = THANK_YOU` | CTR 3.47% — high-intent post-purchase moment |
| `WIDGET_TYPE = ESSENTIAL` | CTR 5.52% |
| `PAGE_TYPE = ORDER_TRACKING` | Largest volume (64% of impressions) but lower CTR (2.52%) |

### Brand & Publisher Signals

- **Mid-popularity brands** outperform both high- and low-frequency brands — a classic ad-fatigue + trust curve (very high frequency → banner blindness; very low → unknown brand).
- **Publisher-level frequency** shows an inverse pattern at the high end: the most-served publishers have lower CTR (0.54–0.96%) vs. mid-tier publishers (3–4%).
- **Category match** between advertiser and publisher drives lift across all page types and widget types.

### User Signals

- Top 1% of users (by LTV) account for 16.6% of total dataset LTV — significant concentration.
- **Discount shoppers** (36.75% of users) and **subscribers** (22.07%) have higher click propensity.
- LTV and AOV distributions are highly right-skewed; log-transforms are required.

### Temporal Signals

- CTR peaks between 5–7 AM UTC and on weekends (Sunday highest).
- CVR shows a sharp spike at ~6 AM UTC — high-intent morning window.
- Daily trend shows weekly seasonality and potential campaign-driven spikes.

---

## Feature Engineering

All features are computed in a **strictly time-aware** manner to prevent leakage: features for a given impression only use data from impressions that occurred before it chronologically.

### Feature Categories (~64 features in final model)

| Category | Features |
|----------|----------|
| **Contextual / Session** | Page type, widget type, brand display placement, OS class, full-screen flag; interaction terms: widget × page type, placement × widget, Thank You × category match, Thank You × full-screen |
| **Brand & Publisher** | Category match, subcategory Jaccard overlap, same-brand indicator; log-scaled brand and publisher popularity; brand–publisher pair identifier with time-aware target encoding |
| **User** | Log-scaled LTV and AOV, LTV per purchase, number of purchases × log(AOV); subscription, discount, and refund flags; cold-start indicator |
| **User Personalization** | Historical user × brand click rate, user × publisher click rate, user × category click rate (all expanding-window, shift(1)); brand and publisher frequency relative to user exposure |
| **Text & Semantic** | Advertiser and publisher description lengths; cosine similarity between `all-MiniLM-L6-v2` sentence embeddings of advertiser and publisher descriptions |
| **Temporal** | Hour, day of week, weekend flag; cyclic sine/cosine encodings to capture periodicity |
| **Target Encoding** | Time-aware expanding-window target encoding for `BRAND_ID`, `PUBLISHER_UUID`, `brand_pub_pair`, and `BRAND_NAME` (smoothing = 20, min_samples_leaf = 10) |

---

## Modeling Approach
For model experimentation and results refer to `/notebooks/modeling/iteration_v1.ipynb` and  `/notebooks/modeling/final_iteration.ipynb`

### Problem Formulation

| Model | Target | Training Data |
|-------|--------|---------------|
| CTR | P(Click = 1) | All 471,676 impressions |
| CVR | P(Convert = 1 \| Clicked = 1) | Clicked impressions only |

The calibrated CTR score is passed as an input feature to the CVR model.

### Algorithm

**LightGBM** was selected for:
- Native categorical feature support (avoids label encoding overhead).
- Speed and scalability on 471k impressions with 64 features.
- Built-in `scale_pos_weight` for class imbalance.
- Strong regularization via L1/L2 and feature/bagging fractions.

### Train / Validation Split

**80% / 20% time-based split** on `SESSION_START_AT_UTC`. All impressions are sorted chronologically and cut at the 80nd percentile. This mirrors production: the model is always trained on past data and validated on future data.

### Hyperparameter Tuning

Optuna with TPE sampler (25 trials for CTR, 20 for CVR), optimizing ROC-AUC with early stopping (patience = 80 rounds).


### Probability Calibration

Isotonic Regression calibration is applied post-training on the validation set. This corrects the systematic over-prediction bias observed in early iterations (V1: mean predicted CTR = 0.286 vs. actual 0.027)

---

## Results — Iteration Comparison

Each iteration added a key capability on top of the previous one.

| Iteration | Key Change | CTR ROC-AUC | CTR PR-AUC | CTR Lift@10% | CVR ROC-AUC | CVR PR-AUC |
|-----------|-----------|------------|-----------|-------------|------------|-----------|
| **V1 — Baseline** | Basic LightGBM, 31 features, no calibration | 0.6967 | 0.0569 | 2.49× | 0.6518 | 0.0619 |
| **Final** | + Target encoding, text embeddings, Optuna tuning, user personalization, calibration, 64 features | **0.7314** | **0.0653** | **2.82×** | **0.7157** | **0.0759** |

### Final Model Metrics

| Metric | CTR Model | CVR Model |
|--------|-----------|-----------|
| ROC-AUC | 0.7314 | 0.7157 |
| PR-AUC | 0.0653 | 0.0759 |
| Log Loss | 0.1135 | 0.1438 |
| Brier Score | 0.0254 | 0.0340 |
| **Lift @ Top 10%** | **2.82×** | **3.20×** |

The top-decile lift indicates the model concentrates ~3× more actual clicks in the top-ranked 10% of impressions compared to random ranking — directly actionable for ad serving prioritization.

### Top Feature Drivers

- **CTR:** Publisher primary category and brand–publisher affinity pair dominate.
- **CVR:** Brand–publisher pair, advertiser description length, and historical user engagement signals.

Feature importance plots are saved in `results/figures/`.

---

## Project Structure

```
disco_ml_assignment/
│
├── data/
│   ├── raw/
│   │   ├── events_train.csv          # Raw impression data (471k rows)
│   │   ├── brand_metadata.csv        # Brand + publisher metadata (342 entries)
│   │   ├── user_metadata.csv         # User behavioral profiles (150k users)
│   │   └── GLOSSARY.md               # Column definitions
│
├── notebooks/
│   ├── eda/
│   │   ├── eda_data_&_features.ipynb     # Full EDA + master dataset creation
│   └── modeling/
│       ├── itertation_v1.ipynb           # Baseline: basic features, no calibration
│       ├── final_iteration.ipynb         # Final end-to-end pipeline (use this)
│
├── src/
│   ├── preprocessing.py      # Unified preprocessing (train + inference modes)
│   ├── train.py             # CLI training script: trains CTR → CVR, saves models
│   └── predict_holdout.py   # CLI inference script: loads models, writes predictions CSV
│
├── results/
│   ├── models/              # Saved .pkl files: model + calibrator pairs per version
│   ├── params/              # Best Optuna hyperparameters as JSON (CTR + CVR)
│   ├── metrics/             # Feature importance CSVs
│   └── figures/             # Feature importance bar plots (gain + split)
│
├── docs/
│   ├── first_version_ctr_cvr_pred.md    # Iteration 1 detailed report
│   └── second_version_ctr_cvr_pred.md  # Final model detailed report
│
├── requirements.txt
└── README.md
```

---

## Notebooks Guide

### `notebooks/eda/eda_data_&_features.ipynb`

**Purpose:** Full exploratory data analysis across all three raw files.

What it covers:
- Raw schema inspection, cardinality, and missing value analysis for events, brands, and users.
- Target distribution (CTR, CVR) and class imbalance characterization.
- Contextual feature analysis: CTR/CVR by page type, widget type, placement, OS class.
- Time-series analysis: CTR/CVR by hour of day, day of week, and daily trend.
- Session-level analysis confirming the 1:1 impression-per-session structure.
- Brand and publisher analysis: category distribution, subcategory richness, description length.
- User cohort analysis: LTV/AOV distributions, discount/subscription/refund rates.
- Outputs: `data/processed/master_events_processed.csv`


### `notebooks/modeling/final_iteration.ipynb`

**Purpose:** The complete, production-quality end-to-end pipeline. Use this as the canonical reference.

What it covers:
- Full preprocessing (`load_and_preprocess_final`): merges, time features, user features, text embeddings, time-aware target encoding, categorical encoding.
- Feature preparation (`prepare_features`): defines the exact feature set used for training.
- Training (`train_model`): Optuna tuning + LightGBM retraining on best params + Isotonic calibration + full metric reporting.
- Sequential pipeline: CTR model trained first, then CTR predictions added to feature set for CVR training.
- Feature importance visualization (gain + split) for both models.
- Saves model and calibrator `.pkl` files to `results/models/`.

---

## How to Run

### Option 1: Notebooks (Recommended for Exploration)

Open and run cells top-to-bottom in this order:

```bash
# 1. EDA
jupyter notebook "notebooks/eda/eda_data_&_features.ipynb"

# 2. Final model (self-contained — runs preprocessing internally)
jupyter notebook "notebooks/modeling/final_iteration.ipynb"
```

### Option 2: Scripts (CLI)

The `src/` scripts provide a clean CLI interface. **Before running, update the data paths** at the bottom of each script (`__main__` block) to point to your local file locations.

```bash
# Train CTR + CVR models and save to results/models/
uv run python src/train.py

# Generate predictions on a holdout set
uv run python src/predict_holdout.py
```

**Output of `train.py`:** `model_ctr.pkl` and `model_cvr.pkl` (each contains a `(model, calibrator)` tuple).

**Output of `predict_holdout.py`:** `predictions_holdout.csv` with columns `pred_click` and `pred_convert`.

**Note:** `preprocessing.py` is shared by both scripts. It accepts an `is_train` flag — in train mode it fits the time-aware target encoders and serializes them to `te_encoders.pkl`; in inference mode (`False`) it reloads those fitted encoders to transform the holdout. If the encoder file is missing, target encoding falls back to the global training mean.

---

## Dependencies

Install all dependencies using `uv`:

```bash
uv sync
```

Or install from `requirements.txt`:

```bash
uv pip install -r requirements.txt
```