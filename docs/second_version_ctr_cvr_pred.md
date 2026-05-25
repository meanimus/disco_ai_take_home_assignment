# CTR & CVR Prediction — Model Design & Evaluation Report

**Author:** Animesh Sahoo
**Date:** May 24, 2026

---

## Executive Summary

This report documents the design, implementation, and evaluation of a two-stage Click-Through Rate (CTR) and Conversion Rate (CVR) prediction system. The models are built to rank advertisements by predicted user engagement, leveraging rich contextual, behavioral, and semantic signals. Both models demonstrate strong ranking performance significantly above random baselines, with practical lift in the top decile that directly supports revenue optimization.

---

## 1. Key Insights

Analysis of the data surfaced the following signals that most strongly drive engagement:

- **Contextual placement signals** — page type (especially post-purchase "Thank You" pages), full-screen brand display placements, and widget type are among the most predictive features.
- **Publisher–advertiser affinity** — the pairing between a specific brand and publisher is the single strongest signal across both CTR and CVR.
- **Category alignment** — whether the advertiser's category matches the publisher's content drives meaningful lift, particularly for CVR.
- **User value signals** — lifetime value (LTV) and average order value (AOV) show non-linear relationships; stronger for CVR than CTR.
- **Temporal patterns** — time of day and day of week carry predictive signal.
- **High-cardinality identifiers** — brand and publisher IDs require careful encoding to avoid overfitting.

Class imbalance and the temporal nature of the data informed all subsequent modeling decisions.

---

## 2. Feature Engineering

### Core Strategy

- Strictly time-aware feature computation to prevent data leakage.
- Rich contextual and personalization signals.
- Semantic text embeddings for advertiser–publisher content similarity.
- Target encoding via expanding windows (no future data visible at training time).

### Feature Categories

**Contextual / Session Features**
- Page type, widget type, brand display placement, and operating system class.
- Derived indicators: post-purchase page flag, full-screen flag, and their interaction with category match.
- Interaction features: widget × page type, placement × widget, category pair.

**Brand & Publisher Features**
- Category and subcategory overlap between advertiser and publisher.
- Brand and publisher popularity scores (log-scaled).
- Brand–publisher pair identifier with associated target-encoded engagement rate.

**User Features**
- Log-scaled lifetime value (LTV) and average order value (AOV), and LTV per purchase.
- Behavioral flags: subscription status, discount usage, and refund history.

**User Personalization (Strictly Time-Aware)**
- Historical click rates for user × brand, user × publisher, and user × category combinations.
- Relative engagement signals: user's preference for a brand versus their baseline category affinity.
- Frequency signals: how often the user has been exposed to each brand and publisher.

**Text & Semantic Features**
- Advertiser and publisher description length.
- Cosine similarity between sentence embeddings (model: `all-MiniLM-L6-v2`) of advertiser and publisher descriptions.

**Temporal Features**
- Hour of day, day of week, and weekend indicator.
- Cyclic encoding (sine/cosine) to capture periodicity.

---

## 3. Modeling Approach

### Problem Formulation

Two separate models are trained:

| Model | Target | Training Data |
|-------|--------|---------------|
| CTR   | P(Click = 1) | All impressions |
| CVR   | P(Convert = 1 \| Clicked = 1) | Clicked impressions only |

The predicted CTR score is included as an input feature in the CVR model to capture the information signal that a user clicked at all.

### Algorithm: LightGBM

LightGBM was selected for:
- Excellent handling of tabular and high-cardinality categorical data.
- Native categorical feature support without manual encoding overhead.
- Speed and scalability suitable for large impression volumes.
- Built-in regularization and native support for class imbalance via `scale_pos_weight`.

### Train / Validation Split

An 80% / 20% time-based split on session start time was used. This mirrors production conditions — the model must generalize to future events, so no future data is used to train or validate on past impressions.

### Hyperparameter Tuning

Optuna was used for automated hyperparameter search (25 trials for CTR, 20 for CVR), optimizing for ROC-AUC with early stopping and L1/L2 regularization.

### Probability Calibration

Isotonic Regression calibration is applied post-training to ensure predicted probabilities are well-calibrated and suitable for use in expected revenue calculations (e.g., eCPM = CTR × CVR × bid).

---

## 4. Evaluation Results

### CTR Model

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.7314 |
| PR-AUC | 0.0653 |
| Log Loss | 0.1135 |
| Brier Score | 0.0254 |
| Lift @ Top 10% | **2.82×** |

### CVR Model

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.7157 |
| PR-AUC | 0.0759 |
| Log Loss | 0.1438 |
| Brier Score | 0.0340 |
| Lift @ Top 10% | **3.20×** |

**Interpretation:** Both models achieve solid ranking performance given the difficulty of the problem (sparse positive labels, high user and brand diversity). A notable result is the CVR model's top-decile lift of 3.2× — exceeding the CTR model — indicating the model is especially effective at identifying which clicks are likely to convert, directly actionable for revenue-weighted ad serving.

### Top Feature Drivers

- **CTR:** Dominated by publisher content category and the brand–publisher affinity pair.
- **CVR:** Brand–publisher pair, advertiser description length, and historical user engagement signals.

---

## 5. Discussion

### Strengths

- Captures publisher–advertiser affinity at granular pair level.
- Leverages high-intent placement moments (post-purchase pages, full-screen formats).
- Incorporates semantic similarity via text embeddings, complementing ID-based signals.
- Personalization through strictly time-aware user–brand history prevents leakage.

### Known Limitations

- **Cold start:** New users and brands with no historical signal are handled by fallback encodings but are not fully solved.
- **Long-tail brands:** Brands with very few impressions have noisy target encodings.
- **Session-level context:** Impressions are currently treated independently; sequential dynamics within a session are not modeled.

### Planned Improvements

- Two-tower architecture for better candidate retrieval and re-ranking separation.
- Multi-task learning with joint CTR and CVR optimization to improve signal sharing.
- Ensemble approach combining LightGBM, CatBoost, and a lightweight neural network.
- Improved cold-start handling via brand metadata embeddings and content-based fallback.
- Sequential user history modeling to capture session-level intent signals.
- Explore uplift modeling options

---

## 6. Production Considerations

| Concern | Detail |
|---------|--------|
| **Feature Store** | Real-time computation of user–brand counters and target encodings is required for low-latency serving. |
| **Distribution Drift** | Publisher and brand distributions shift over time; drift monitoring is required for both feature inputs and model outputs. |
| **Placement Leakage** | Placement features must be isolated per surface in production, as different ad surfaces have different baseline engagement rates. |
| **Catalog Diversity** | Ranking optimization must be balanced against catalog diversity to avoid over-concentrating delivery on historically high-CTR brands. |
| **Experimentation** | Online A/B testing infrastructure is required before any production rollout. |
| **Scale** | At billions of impressions per day, a two-stage retrieval + ranking pipeline (e.g., approximate nearest neighbors for retrieval) is recommended. |
