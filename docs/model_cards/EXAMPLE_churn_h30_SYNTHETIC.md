> **SYNTHETIC EXAMPLE.** Generated from fake data by `scripts/train.py` to show the format. These numbers say nothing about real Kharchify performance.

# Model card: churn_h30 (churn_rule_202612071220)

| Field | Value |
| --- | --- |
| Tenant (training cohort) | tenant_demo |
| Generated | 2026-12-07T12:20:13.633986+00:00 |
| Status | staging until shadow test + approval |
| Authority | advisory only: scores/recommendations |

## Intended use
Advisory 30-day inactivity (churn) probability per customer, used by the platform to prioritise retention actions. Calibrated probabilities; reason codes are rule-based signals, not causal.

## Out of scope
- Awarding/deducting points, redeeming rewards, wallet changes, sending messages, applying discounts.
- Individual-level decisions without platform business-rule, consent and budget checks.

## Training data and gates
```json
{
  "rows": 30841,
  "positives": 14157,
  "negatives": 16684,
  "required": {
    "rows": 500,
    "positives": 50,
    "negatives": 50
  }
}
```

## Evaluation
```json
{
  "selected": "baseline_rule",
  "selection_basis": "validation PR-AUC gain >= min_improvement_over_baseline and Brier not worse",
  "validation_improvement_pr_auc": -0.0061,
  "hyperparameters": null,
  "baseline_validation": {
    "n": 5098,
    "base_rate": 0.4508,
    "roc_auc": 0.7737,
    "pr_auc": 0.7871,
    "brier": 0.191,
    "log_loss": 0.5747,
    "ece": 0.081,
    "lift_top_decile": 2.1531
  },
  "classifier_validation": {
    "n": 5098,
    "base_rate": 0.4508,
    "roc_auc": 0.7922,
    "pr_auc": 0.781,
    "brier": 0.1744,
    "log_loss": 0.5194,
    "ece": 0.0,
    "lift_top_decile": 2.1531
  },
  "baseline_test": {
    "n": 5768,
    "base_rate": 0.4594,
    "roc_auc": 0.7591,
    "pr_auc": 0.7729,
    "brier": 0.198,
    "log_loss": 0.5928,
    "ece": 0.0748,
    "lift_top_decile": 2.0897
  },
  "classifier_test": {
    "n": 5768,
    "base_rate": 0.4594,
    "roc_auc": 0.7789,
    "pr_auc": 0.7615,
    "brier": 0.187,
    "log_loss": 0.5479,
    "ece": 0.0469,
    "lift_top_decile": 2.0897
  },
  "chosen_test": {
    "n": 5768,
    "base_rate": 0.4594,
    "roc_auc": 0.7591,
    "pr_auc": 0.7729,
    "brier": 0.198,
    "log_loss": 0.5928,
    "ece": 0.0748,
    "lift_top_decile": 2.0897
  },
  "calibrator": "PlattCalibrator",
  "data_window": {
    "first_obs": "2025-11-25 09:41:00+00:00",
    "last_obs": "2026-10-20 09:41:00+00:00",
    "as_of": "2026-11-20T12:00:00+00:00",
    "horizon_days": 30,
    "train_rows": 13261,
    "val_rows": 5098,
    "test_rows": 5768
  }
}
```

## Subgroup performance and fairness flags
```json
{
  "overall": {
    "n": 5768,
    "base_rate": 0.4594,
    "roc_auc": 0.7591,
    "pr_auc": 0.7729,
    "brier": 0.198,
    "log_loss": 0.5928,
    "ece": 0.0748,
    "lift_top_decile": 2.0897
  },
  "groups": [
    {
      "n": 3423,
      "base_rate": 0.4812,
      "roc_auc": 0.7534,
      "pr_auc": 0.7828,
      "brier": 0.2019,
      "log_loss": 0.6043,
      "ece": 0.0823,
      "lift_top_decile": 1.9932,
      "dimension": "grp_outlet",
      "group": "out_1",
      "status": "ok",
      "mean_predicted": 0.456,
      "calibration_gap": 0.0252
    },
    {
      "n": 2345,
      "base_rate": 0.4277,
      "roc_auc": 0.766,
      "pr_auc": 0.7565,
      "brier": 0.1922,
      "log_loss": 0.5761,
      "ece": 0.0671,
      "lift_top_decile": 2.2481,
      "dimension": "grp_outlet",
      "group": "out_2",
      "status": "ok",
      "mean_predicted": 0.4259,
      "calibration_gap": 0.0018
    },
    {
      "n": 1021,
      "base_rate": 0.477,
      "roc_auc": 0.7807,
      "pr_auc": 0.8125,
      "brier": 0.191,
      "log_loss": 0.5805,
      "ece": 0.1101,
      "lift_top_decile": 2.0143,
      "dimension": "grp_channel",
      "group": "delivery_heavy",
      "status": "ok",
      "mean_predicted": 0.4656,
      "calibration_gap": 0.0114
    },
    {
      "n": 4747,
      "base_rate": 0.4557,
      "roc_auc": 0.7544,
      "pr_auc": 0.7636,
      "brier": 0.1994,
      "log_loss": 0.5955,
      "ece": 0.0692,
      "lift_top_decile": 2.0928,
      "dimension": "grp_channel",
      "group": "in_person",
      "status": "ok",
      "mean_predicted": 0.439,
      "calibration_gap": 0.0167
    },
    {
      "n": 1620,
      "base_rate": 0.5549,
      "roc_auc": 0.8108,
      "pr_auc": 0.8547,
      "brier": 0.1826,
      "log_loss": 0.5568,
      "ece": 0.0908,
      "lift_top_decile": 1.7019,
      "dimension": "grp_tenure",
      "group": "90-180d",
      "status": "ok",
      "mean_predicted": 0.508,
      "calibration_gap": 0.0469
    },
    {
      "n": 1600,
      "base_rate": 0.4475,
      "roc_auc": 0.6984,
      "pr_auc": 0.6766,
      "brier": 0.2243,
      "log_loss": 0.6617,
      "ece": 0.0735,
      "lift_top_decile": 1.8436,
      "dimension": "grp_tenure",
      "group": "<90d",
      "status": "ok",
      "mean_predicted": 0.3751,
      "calibration_gap": 0.0724
    },
    {
      "n": 2548,
      "base_rate": 0.4062,
      "roc_auc": 0.7634,
      "pr_auc": 0.7619,
      "brier": 0.1912,
      "log_loss": 0.5724,
      "ece": 0.1097,
      "lift_top_decile": 2.4134,
      "dimension": "grp_tenure",
      "group": ">180d",
      "status": "ok",
      "mean_predicted": 0.446,
      "calibration_gap": 0.0398
    },
    {
      "n": 4059,
      "base_rate": 0.3898,
      "roc_auc": 0.7501,
      "pr_auc": 0.7328,
      "brier": 0.1919,
      "log_loss": 0.5776,
      "ece": 0.094,
      "lift_top_decile": 2.4834,
      "dimension": "grp_cadence",
      "group": "fast_cadence",
      "status": "ok",
      "mean_predicted": 0.4139,
      "calibration_gap": 0.0241
    },
    {
      "n": 915,
      "base_rate": 0.5475,
      "roc_auc": 0.6393,
      "pr_auc": 0.7146,
      "brier": 0.2455,
      "log_loss": 0.7054,
      "ece": 0.1006,
      "lift_top_decile": 1.6859,
      "dimension": "grp_cadence",
      "group": "slow_cadence",
      "status": "ok",
      "mean_predicted": 0.4741,
      "calibration_gap": 0.0734
    },
    {
      "n": 794,
      "base_rate": 0.7141,
      "roc_auc": 0.8145,
      "pr_auc": 0.9037,
      "brier": 0.1743,
      "log_loss": 0.5406,
      "ece": 0.1528,
      "lift_top_decile": 1.294,
      "dimension": "grp_cadence",
      "group": "unknown_cadence",
      "status": "ok",
      "mean_predicted": 0.5613,
      "calibration_gap": 0.1528
    }
  ],
  "flags": [
    "grp_cadence=slow_cadence: ROC-AUC 0.12 below overall",
    "grp_cadence=unknown_cadence: mean prediction off by 0.15 from observed rate"
  ]
}
```

## Stability
```json
{
  "psi": 0.007,
  "ks_statistic": 0.0323,
  "mean_a": 0.4408,
  "mean_b": 0.4465
}
```

## Known limitations
- Trained on one restaurant cohort; do not reuse for another tenant.
- Inactivity != churn: some customers legitimately visit rarely.
- Calibration is validated on a chronological holdout, not on future seasons or menu changes.
