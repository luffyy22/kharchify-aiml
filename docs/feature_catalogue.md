# Feature catalogue

Computed by `src/features/compute.py::build_snapshot` as of a timestamp `t`, per tenant (optionally per outlet), using only events with `occurred_at <= t` and `completed_at <= t`. Snapshots are cached per (tenant, outlet, hour bucket, store version). All features are numeric and contain **no direct identifiers or sensitive attributes**.

| Feature | Definition | Used by |
| --- | --- | --- |
| `n_orders_total` | Completed, identified, non-fully-refunded orders up to `t` | all |
| `days_since_last_completed_order` | `t` minus latest `completed_at`, in days | segments, churn |
| `tenure_days` | `t` minus min(customer `created_at`, first order) | segments, churn |
| `completed_orders_30d`, `completed_orders_90d`, `completed_orders_180d` | Orders completed within the window | segments, churn |
| `net_spend_30d`, `net_spend_90d`, `net_spend_180d` | Sum of `max(net_amount - refund_amount, 0)` within the window | segments, churn |
| `average_order_value` | Mean corrected net spend per order | churn, audience |
| `visit_gap_mean`, `visit_gap_std` | Mean / std of days between consecutive orders | churn, segments |
| `prev_gap_days` | Gap between the last two orders | segments (Recovered) |
| `unique_categories` | Distinct menu categories ordered | churn |
| `category_entropy` | Shannon entropy of the customer's category mix | churn |
| `discount_share` | Share of orders with `discount > 0` | segments, churn |
| `refund_rate` | Share of orders with a refund | churn |
| `order_frequency_trend` | (orders last 30d - avg 30d-rate of days 31-90) / max(that rate, 1), clipped to [-1, 10] | churn |
| `spend_trend` | Same for corrected net spend (denominator: max(prior spend, AOV)) | churn |
| `visit_interval_deviation` | (days since last order - mean gap) / max(std gap, 1), clipped to [-10, 50]; cadence-relative inactivity | churn, reasons |
| `delivery_share` | Share of orders with channel `delivery` | churn |
| `campaigns_received_90d` | Campaign `sent`/`delivered` events in 90 days | churn, reasons |
| `campaign_redemptions_90d` | Campaign `redeemed` events in 90 days | churn, reasons |
| `reward_redemptions_180d` | Loyalty `redeem` events in 180 days | churn, reasons |
| `loyalty_events_180d` | All loyalty events in 180 days | churn |

Derived, not stored as features: `preferred daypart` (outlet-local time, used by affinity), customer×category and customer×item recency-weighted frequencies (half-life 60 days, affinity), item co-occurrence lift, outlet/daypart popularity.

**Excluded on purpose:** name, phone, email, address, gender, age, religion, health, income or any proxy; free-text feedback; message content. A test (`test_no_sensitive_attributes_in_features...`) guards the feature list.
