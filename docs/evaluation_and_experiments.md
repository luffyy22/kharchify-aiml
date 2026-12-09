# Evaluation, acceptance gates and experiment rules

## Acceptance gates (spec section 10) and where they are implemented
| Capability | Gate | Code |
| --- | --- | --- |
| Segmentation | coverage, stability, interpretability | `segment_customers`, `segment_stability`, tests |
| Churn | chronological splits, embargo ≥ horizon, beats days-since-last-visit baseline on validation, calibration (ECE, Brier, reliability), precision/recall@K, lift, subgroup + stability checks | `train_churn`, `classification_report`, `subgroup_report`, `precision_recall_at_k_fraction` |
| Product affinity | beat popularity on temporal holdout: recall@K, hit rate, NDCG@K, coverage | `affinity_backtest` |
| Reward ranking | no ineligible reward ever returned; cost guardrails; replay vs rule baseline (indicative) | `reward_guardrail_simulation`, `reward_replay` |
| Response model | compare with random and segment baselines; selection-bias flag | `response_baselines`, `train_response_model` |
| Uplift | valid randomized design, power note, ITT, CI, holdout validity | `estimate_uplift`, `train_uplift_model` |
| Menu forecast | beat the overall-mean baseline by ≥ 3% WAPE in a rolling-origin backtest, else serve the baseline; refuse < 21 observed days | `forecast_demand` |
| LLM insights | tool selection, refusals, 100% numeric grounding | `run_insight_eval` |
| Chatbot | security suite 100% pass | `tests/test_chatbot.py`, `run_chat_eval` |

Run: `python scripts/run_evals.py --events <dir> --tenant T --as-of <ts> --campaign <id>`.
**Real-data results are not available yet.** `docs/examples/*synthetic*` come from fake data to show the format.

## Online experiment rules (spec 10.1)
1. **Pre-register** (`ExperimentPlan` + `validate_plan`): primary metric, guardrails (`contribution_margin, discount_cost, opt_out_rate, complaint_rate, customer_fatigue`), window (≥7 days), minimum detectable effect, baseline rate, α, power.
2. **Size it**: `required_sample_size_per_arm(baseline, mde)`; `minimum_detectable_effect(n, baseline)`.
3. **Randomize at customer level** (`assign_arms`, deterministic, optional strata). A customer in two arms invalidates the estimate (`invalid_customer_in_multiple_arms`).
4. **Log assignment before sending**; control receives no offer.
5. **Analyse intent-to-treat**; delivered/opened subsets are reported separately and flagged non-randomized.
6. **Monitor guardrails** per arm (`guardrail_report`: opt-outs, low ratings as a complaint proxy, discount cost). Explicit complaint/fatigue events are not in contract v1.0 — ask the platform to add them.
7. Historical before/after comparisons are never used as proof of incremental impact.

### Pre-registration template
```
campaign_id: | owner: | date: | hypothesis:
primary_metric: incremental_conversion | window_days: | baseline_rate: | MDE: | alpha: 0.05 | power: 0.80
treatment_share: | randomization: customer-level, salt: | stratification: 
guardrails: contribution_margin, discount_cost, opt_out_rate, complaint_rate, customer_fatigue (+ stop rule)
analysis: ITT; bootstrap 95% CI; delivered subset reported separately
decision rule: ship if CI lower bound > 0 AND contribution margin per customer > 0 AND no guardrail breach
```

## KPI definitions (spec section 15) — `src/evaluation/kpis.py`
Repeat purchase rate (cohort, fully-observed window) · time to second order (right-censored note) · at-risk recovery rate (with holdout comparison) · incremental conversion lift (CI) · incremental contribution margin (after discount/reward cost; margin rate and offer cost are inputs or defaults with a caveat) · recommendation acceptance (needs `recommendation` events) · model coverage · calibration (ECE) · AI service cost per 1,000 scored customers and per active outlet (LLM $ measured; compute $ must be supplied). KPIs are computed from source events, not model logs.
