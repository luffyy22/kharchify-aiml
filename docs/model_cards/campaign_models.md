# Model card: campaign response, audience scoring and uplift

| Component | Approach | Gate |
| --- | --- | --- |
| Cohort response baseline | Beta-smoothed historical redemption rate by segment × reward type | none (always available, labelled `cohort_response_baseline`) |
| Response propensity model | `HistGradientBoostingClassifier` on features at assignment time, calibrated | ≥ 1000 exposed, ≥ 50 responders. Flags selection bias unless trained only on valid randomized data |
| Audience score | objective-weighted blend (response, optional calibrated churn risk, AOV for revenue) | — |
| Uplift estimate (campaign level) | intent-to-treat difference in conversion / net revenue / contribution margin with bootstrap 95% CI, pre-period balance (SMD), optional sample-ratio test | valid design: randomized, assignment logged before send, clean control, complete window, ≥ 200 per arm |
| Uplift model (customer level) | two-model T-learner on randomized campaigns | ≥ 500 per arm and holdout top-third uplift − bottom-third ≥ 2 points and Qini > 0, otherwise `valid=false` and not used |

**Not claimed:** propensity is not uplift; delivered/opened subsets are reported separately and flagged non-randomized; before/after comparisons are never presented as proof.
**Consent:** if `offer_context.channel` is set, customers without a *granted* marketing consent record for that channel are excluded (`CONSENT_WITHDRAWN`, `NO_CONSENT_RECORD`). The platform remains the hard filter.
**Power:** each estimate reports the minimum detectable effect at 80% power; underpowered runs say so.
