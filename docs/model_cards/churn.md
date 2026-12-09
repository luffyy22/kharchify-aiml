# Model card: churn / inactivity propensity (`churn_h{14|30|60}`)

**Label:** among customers active at observation date *t* (≥1 completed order in the last 180 days), 1 if **no** completed order occurs in (t, t+H]. Observation dates weekly; label windows fully observed; fully refunded orders are not visits.
**Models:** (a) days-since-last-visit baseline (Platt-calibrated); (b) gradient-boosted classifier (scikit-learn `HistGradientBoostingClassifier`; LightGBM/XGBoost can be substituted once approved) calibrated by Platt or isotonic scaling on a validation split. Four small hyper-parameter settings are compared on validation PR-AUC.
**Selection rule:** the classifier ships only if it beats the baseline on **validation** PR-AUC by ≥ 0.01 and its Brier score is not worse; otherwise the calibrated baseline ships. Test metrics are reported once, never used for selection.
**Splits:** chronological train/validation/test with an embargo ≥ horizon between splits (`assert_time_split_valid`).
**Data gates:** ≥ 500 rows, ≥ 50 positives, ≥ 50 negatives, single-class splits refused → `InsufficientDataError` → `insufficient_data`.
**Outputs:** calibrated probability, band (low < 0.30 ≤ medium < 0.60 ≤ high), reason codes with human text, confidence, model version, freshness. Customers with < 2 orders → `insufficient_data`.
**Reason codes:** rule-based signals (visit gap above the customer's own cadence, declining frequency/spend, long inactivity, discount dependence, low reward engagement, no campaign response, limited history) — descriptive, **not causal**.
**Fairness/stability checks:** per outlet, channel, tenure and cadence subgroup AUC/calibration gaps; score PSI over time; flags are written into the card.
**Known limitations:** inactivity is not churn (cadence-aware feature and a cadence subgroup report mitigate); trained per tenant — never pooled across restaurants; seasonality, menu changes and promotions can shift behaviour (monitored via PSI).
A generated example (synthetic data) is in `EXAMPLE_churn_h30_SYNTHETIC.md`.
