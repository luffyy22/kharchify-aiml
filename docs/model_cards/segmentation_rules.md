# Model card: RFM & lifecycle segmentation (`segments_rules_1.0.0`)

**Type:** deterministic, configurable rules (no learned parameters) — `src/models/segmentation.py`, thresholds in `configs/default.yaml → segments`.
**Intended use:** explainable customer lifecycle labels for dashboards, campaign targeting and as features to other models.
**Out of scope:** any money/points decision; inferring demographics.

| Segment | Rule (evaluated in this order) |
| --- | --- |
| Unknown | no completed orders (`NO_COMPLETED_ORDERS`) |
| New | tenure ≤ 30 days and ≤ 2 orders, or a thin-history customer (`INSUFFICIENT_HISTORY`) |
| Recovered | previous gap ≥ 120 days and last order within 45 days |
| Lapsed | days since last order ≥ 120 |
| At Risk | days since last order ≥ max(30, 2 × the customer's mean gap) (≥3 orders) or ≥ 60 days (fewer orders) |
| High Value/VIP | 180-day net spend ≥ tenant 80th percentile (and spend is not identical for everyone) and ≥ 4 orders in 180 days |
| Discount Sensitive | discount share ≥ 35% with ≥ 3 orders |
| Active Regular | ≥ 3 orders in 90 days |
| Promising | everything else |

Outputs: segment, lifecycle stage, RFM values (recency days, 90-day frequency and spend, quintile scores), reason codes, `quality_flag`, `confidence` (history depth), effective time, feature window, model version.
**Evaluation:** coverage (every customer with a snapshot receives a label), segment stability (`segment_stability`), unit tests for each rule, degenerate-distribution test.
**Limitations:** thresholds are defaults, to be tuned per restaurant type; segments are mutually exclusive, so e.g. "lapsed high-value" is answered with a lifetime-spend filter in the insights tools.
