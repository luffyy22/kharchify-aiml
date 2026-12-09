# Model card: product & category affinity (`affinity_stats_1.0.0`)

**Type:** statistical ranker — recency-weighted customer item/category frequency (half-life 60 days) + damped basket co-occurrence lift + outlet/daypart popularity. Item-item collaborative filtering is blended in only above `affinity.cf_min_orders` (5,000 orders).
**Rebuilt** from the event store when data changes (cached per tenant/store-version); not a persisted artifact.
**Intended use:** "what might this customer like" suggestions to be shown by the platform.
**Hard rules:** never returns inactive/unavailable items; never makes allergen/dietary claims; unknown customers get a popularity fallback flagged `insufficient_data`.
**Evaluation gate:** must beat the popularity baseline on a temporal holdout (`affinity_backtest`: recall@K, hit rate, NDCG@K, catalogue coverage). Synthetic example (not real): NDCG@5 0.33 vs 0.15 baseline, coverage 100% vs 25% — see `docs/examples/evaluation_report_synthetic.json`.
**Limitations:** no semantic understanding of dishes; new menu items rely on popularity/co-occurrence until they have orders; seasonality is not modelled.
