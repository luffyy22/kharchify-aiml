# Model card: next-best reward ranker (`rewards_rules_1.0.0`)

**Type:** rule + smoothed-history ranker over **candidates supplied by the platform**. Score = 0.40·segment/reward-type prior + 0.30·historical redemption rate (Beta-smoothed, k=20) + 0.15·category preference + 0.15·(1 − fatigue) + 0.10·prior redemption; `rank_score = response_score − cost_weight(objective) × relative cost`.
**Objectives:** `retention`, `revenue`, `margin` (cost weights 0.15 / 0.25 / 0.50).
**Safety filter (advisory mirror of platform rules):** inactive, not yet active, expired, outside outlet scope, over budget, above per-customer cost cap → excluded with a reason. The platform must re-validate.
**Outputs:** ranked IDs, `response_score` (**not** a calibrated probability), `expected_incremental_lift` (only from a valid randomized campaign for the same reward type, otherwise `null`), reason codes, constraints considered, confidence, caveats.
**Evaluation:** guardrail simulation (500 random candidate sets → zero ineligible returned), naive logged-policy replay vs rule-only and random (indicative only). A randomized reward test is required before claiming an improvement.
**Limitations:** no per-customer learned model yet; response history is small until campaigns accumulate; replay cannot show causal benefit.
