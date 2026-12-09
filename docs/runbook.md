# Monitoring and operations runbook

## What to watch (`/metrics`, `/ready`, `GET /v1/ops/data-health/{tenant}`, `scripts/run_evals.py`)

| Signal | Source | Warn / alert | First action |
| --- | --- | --- | --- |
| Data freshness | `freshness_report` | > 72h → `stale_features` responses | check the platform export; the service refuses to score stale data |
| Order volume anomaly | `volume_anomaly` (last full day vs trailing median) | ratio < 0.3 or > 3 | check POS/export outage or duplicate floods |
| Rejected / duplicate / quarantined events | `ingest_rejected_total`, `ingest_duplicates_total`, `ingest_quarantined_batches_total` | any quarantine | inspect `Ingestor.quarantine` and dead letters; fix contract mapping; replay |
| Item-sales feed (`item_sales` in data-health): days since last data, missing calendar days, price changes, last-day volume anomaly | `item_sales_health` | days_since_last_data > 3; any missing day; ratio < 0.3 or > 3 | check the daily export; missing days are treated as missing, not zero |
| Unmapped outlet / customer shares, anonymous share, refund lag | `mapping_gaps`, `refund_lag` | unknown outlet > 0; anonymous > 50% | fix master-data feed |
| Feature drift | PSI vs training reference (`feature_drift_alerts` gauge) | PSI ≥ 0.10 warn, ≥ 0.25 alert | review season/menu change; consider retrain |
| Calibration / quality | ECE and AUC on fresh labelled windows (`train_all` report, `run_evals`) | ECE worse by > 0.05 | retrain or fall back to baseline |
| Latency & timeouts | `latency p95`, `timeouts_total` | p95 > 500 ms; any timeout burst | check batch sizes, snapshot cache, host capacity |
| Model availability | `/ready → model_availability` | tenant without production model | rule-baseline bands are served; train/promote |
| Security | `auth_failures_total`, `cross_tenant_denied_total`, `scope_denied_total` | spikes | investigate credentials; rotate tokens |
| Chat | `chat_refusals_total`, `chat_no_source_total`, `chat_injection_flags_total`, `chat_post_check_drops_total`, `chat_permission_changes_total` | `post_check_drops` rising = stale index/permissions lag | reindex/revoke; check permission sync |
| Cost | `ai_service_cost` (LLM $ + supplied compute $) per 1,000 scored customers / active outlet | agree budget | tune cache, batch size, LLM usage |

## Retraining and release
1. `python scripts/train.py --events <dir> --tenant T --as-of <cutoff>` → artifact in **staging**, model card, shadow report.
2. Review the card (metrics vs baseline, subgroup flags, stability).
3. `scripts/release.py shadow ...` then `canary --approved-by <name> --canary-percent 10` then `production --approved-by <name>`.
4. Watch canary stats; `ModelRegistry.auto_rollback(tenant, model, canary_stats, baseline_stats)` or `scripts/release.py rollback`.
5. Pin during incidents: `MODEL_CHURN_VERSION=<registered version>`.

## Incident playbooks
* **Scores look wrong** → check `data-health`, drift gauge, feature snapshot fingerprint for the as-of time, then pin/rollback.
* **Bad export batch** → it is quarantined whole; fix mapping, resend; dead letters can be replayed after a contract fix.
* **Customer erasure request** → `POST /v1/privacy/erase`; confirm the response; schedule retraining within the agreed window.
* **Document must disappear now** → `POST /v1/knowledge/revoke` (removes vectors, invalidates caches); verify via `sources`.
* **Permission model changed** → bump `perm_version` in minted claims or provide the live permission service; answers recompute every turn.
* **Suspected prompt-injection document** → look for `INJECTION_PATTERN_IN_SOURCE` in audit flags; retire or fix the document; reindex.
* **Model unavailable / timeouts** → platform falls back to its deterministic rules; no AI call is required for loyalty mechanics.

## Fallback matrix
See `docs/architecture.md → Fallbacks`.
