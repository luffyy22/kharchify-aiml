# API specification (schema version 1.0)

OpenAPI document: `docs/openapi.json` (regenerate with `python scripts/export_schemas.py`). JSON Schemas: `schemas/api/`.
The service is **advisory only**: no endpoint awards points, edits wallets, applies discounts, sends messages or launches campaigns.

## Conventions

* **Auth**: `Authorization: Bearer <service token>`. A token maps to `{service, tenants[] | ["*"], scopes[]}` (env `KHARCHIFY_ML_SERVICE_TOKENS`). Unknown token → 401. Token not allowed for the body's `tenant_id` → 403. Missing scope → 403.
* **Every request body** carries `request_id` (≤128 chars), `schema_version` (`"1.0"`), `tenant_id`; optional `outlet_id`, `as_of` (timezone-aware; future values rejected).
* **Strict validation**: unknown fields (e.g. `phone`) → `422 validation_error`. Customer IDs that look like phone numbers → 422.
* **Batching**: `customer_ids` ≤ `MAX_BATCH_CUSTOMERS` (500). `page_size` + `cursor` return `next_cursor` for the next page (resend the same body with the cursor).
* **Rate limit**: per tenant per minute (`api.rate_limit_per_minute`) → 429.
* **Timeout**: scoring calls exceeding `INFERENCE_TIMEOUT_MS` → `504 model_unavailable`; the platform should fall back to its own deterministic rules.
* **Size**: bodies above `api.max_request_bytes` → 413.

### Statuses (field `status`, also per result)

| Status | Meaning |
| --- | --- |
| `ok` | scored |
| `insufficient_data` | not enough history/data/sample; **no score is manufactured** |
| `stale_features` | source data older than `features.max_data_staleness_hours` (72h); no scores returned |
| `unsupported_request` | unsupported horizon/schema version, refused or unmatched question |
| `model_unavailable` | model/timeout/tool failure; use deterministic fallback |
| `validation_error` | schema or semantic validation failed |

Extension: audience scoring may mark an individual customer `excluded` (consent not granted). Chat uses its own statuses (below).

### Error envelope

```json
{"request_id":"req-1","status":"validation_error","message":"Request failed schema validation.",
 "errors":[{"loc":["body","customer_ids"],"msg":"List should have at least 1 item","type":"too_short"}]}
```

### Response envelope (scoring endpoints)

`request_id, tenant_id, schema_version, status, scored_at, feature_as_of, data_freshness, results[], next_cursor, caveats[]` — every prediction also carries `model_version`; reasons are `{code, text}` pairs.

## Endpoints

| Method & path | Purpose | Notes |
| --- | --- | --- |
| `POST /v1/segments/score` | RFM + lifecycle segment per customer | unknown/thin history → `Unknown`/`New` with `quality_flag: insufficient_history` |
| `POST /v1/churn/score` | calibrated inactivity risk | `horizon_days` ∈ {14,30,60}; no trained model → rule band, `risk_probability: null`, `calibrated: false` |
| `POST /v1/rewards/rank` | rank **supplied** reward candidates | ineligible candidates are excluded with a reason; `response_score` is not a probability |
| `POST /v1/products/affinity` | product & category affinity | unavailable items never returned; unknown customer → popularity fallback flagged `insufficient_data` |
| `POST /v1/campaigns/audience-score` | rank customers for a campaign | consent filter when `offer_context.channel` is given; propensity ≠ uplift |
| `POST /v1/campaigns/uplift-estimate` | treatment-vs-control estimate | only with a valid randomized design, else `insufficient_data` + `validity_status` |
| `POST /v1/insights/query` | natural-language insights | allow-listed analytics tools only |
| `POST /v1/menu/performance` | *(extension)* item/category performance from daily item sales | `window_days` (7-365, anchored at the last trading day), `top_n`, `category_id`; descriptive, so old data is allowed but labelled |
| `POST /v1/menu/forecast` | *(extension)* daily demand forecast with backtest | `horizon_days` ≤ 14, `level` total/category/item + `target_id`; stale data → `stale_features` |
| `GET /v1/ops/data-capabilities/{tenant}` | *(extension)* what the data supports and what to export next | tenant-scoped credential |
| `POST /v1/ingest/events` | *(extension)* secure event ingestion | tenant-scoped; quarantine; reports accepted/duplicates/rejected |
| `POST /v1/privacy/erase` | *(extension)* erase a customer | scope `privacy:erase` |
| `GET /v1/ops/data-health/{tenant}` | *(extension)* data-quality monitors | operator credential |
| `GET /health`, `GET /ready` | liveness / readiness (stores, registry, chat embedder, model availability) | no tenant data |
| `GET /metrics` | *(extension)* Prometheus text | operator credential |

### Example: churn

Request
```json
{"request_id":"req-8841","schema_version":"1.0","tenant_id":"tenant_demo","outlet_id":"out_1","horizon_days":30,
 "customer_ids":["cust_000123","cust_000456"]}
```
Response (trained, calibrated model)
```json
{"request_id":"req-8841","tenant_id":"tenant_demo","schema_version":"1.0","status":"ok",
 "scored_at":"2026-11-20T12:00:01+00:00","feature_as_of":"2026-11-20T12:00:00+00:00",
 "data_freshness":"2026-11-20T10:02:00+00:00","next_cursor":null,"caveats":[],
 "results":[{"customer_id":"cust_000123","status":"ok","prediction":{
   "risk_probability":0.71,"risk_band":"high","horizon_days":30,
   "reason_codes":["VISIT_GAP_ABOVE_BASELINE","ORDER_FREQUENCY_DECLINING"],
   "reasons":[{"code":"VISIT_GAP_ABOVE_BASELINE","text":"Time since the last visit is longer than this customer's usual gap between visits."}],
   "confidence":"high","calibrated":true,"model_version":"churn_hgb_202611201200",
   "data_freshness":"2026-11-20T10:02:00+00:00","scored_at":"2026-11-20T12:00:01+00:00","feature_as_of":"2026-11-20T12:00:00+00:00"}},
  {"customer_id":"cust_000456","status":"insufficient_data","note":"Fewer completed orders than needed to score; no score was manufactured.","prediction":{"risk_probability":null,"risk_band":null,"reason_codes":["LIMITED_HISTORY"]}}]}
```

### Example: rewards/rank (candidates are supplied by the platform)

```json
{"request_id":"r2","schema_version":"1.0","tenant_id":"tenant_demo","customer_id":"cust_000123","outlet_id":"out_1",
 "objective":"retention","top_n":3,
 "candidates":[{"reward_id":"rw_pct10","reward_type":"discount_percent","cost_estimate":40},
               {"reward_id":"rw_free_dessert","reward_type":"free_item","cost_estimate":70,"eligible_category_ids":["desserts"],
                "active_to":"2027-01-01T00:00:00Z","budget_remaining":5000}]}
```
Returns `ranked_rewards[{reward_id, rank, response_score, rank_score, expected_incremental_lift, reason_codes, constraints_considered}]`, `excluded[{reward_id, excluded_reason}]` (`INACTIVE, NOT_YET_ACTIVE, EXPIRED, OUT_OF_OUTLET_SCOPE, OVER_BUDGET, EXCEEDS_PER_CUSTOMER_COST_CAP`), `confidence`, caveats. `expected_incremental_lift` is `null` unless a valid randomized estimate exists for that reward type.

### Example: uplift-estimate

Request: `campaign_id`, optional `treatment_arm`, `control_arm`, `outcome_window_days` (default 14), `margin_rate`, `offer_cost_per_redemption`, `expected_treatment_share`.
Response fields: `validity_status` (`valid_randomized`, `valid_with_warnings`, `invalid_no_control`, `invalid_not_randomized`, `invalid_assignment_after_send`, `invalid_control_contaminated`, `invalid_customer_in_multiple_arms`, `window_incomplete`, `insufficient_sample`, `sample_ratio_mismatch`, `no_assignment_events`), `uplift_estimate{incremental_conversion, incremental_net_revenue_per_customer, incremental_contribution_margin_per_customer (each value + 95% CI), analysis: "intent-to-treat", delivered_subset_comparison (non-randomized, flagged)}`, `interval`, `sample_size` (arms, SMD checks, minimum detectable effect), `funnel` (assigned → sent → delivered → viewed → clicked → redeemed), `caveats`.

### Example: menu/forecast (item-level data, no customers needed)

```json
{"request_id":"m1","schema_version":"1.0","tenant_id":"tenant_csv_demo","as_of":"2026-11-18T00:00:00Z","horizon_days":7,"level":"total"}
```
Returns `results[0]`: `method` (`weekday_mean` etc.), `history`, `forecast[{date, weekday, forecast_units, low, high}]`, `backtest{points, metrics{method:{wape, mae}}, improvement_over_baseline}` and caveats. `level:"category"|"item"` needs `target_id`; an item with fewer than 10 selling days → `insufficient_data`. When the latest data is older than 72h (relative to `as_of`) the status is `stale_features`: pass an earlier `as_of` for a historical backtest or send fresh data.
`/v1/menu/performance` returns `period, totals, top_items_by_units, top_items_by_revenue, bottom_items_by_revenue, categories, abc_summary, no_sales_in_period, rising, falling, weekday_pattern` (each item: units, revenue, share, ABC class, price tier, price-based quadrant, trend with z-score).
`/v1/products/affinity` falls back to recency-weighted item popularity when there are no customer-level orders (response `popularity_source: "item_sales_daily"`, status `insufficient_data`, caveat "not personalised").

### Example: insights/query

```json
{"request_id":"q1","schema_version":"1.0","tenant_id":"tenant_demo","user_role":"owner","outlet_scope":null,
 "question":"Which customer segment has reduced visits?","date_range":{"start":"2026-10-20T00:00:00Z","end":"2026-11-19T00:00:00Z"}}
```
Returns `answer, metric_sources, definitions, period, outlet_scope, comparison_baseline, sample_size, caveats, refusal_code`. Supported questions also include best-selling items, revenue by category and demand by weekday (from daily item sales). Refusals: `PII_REQUEST, ARBITRARY_QUERY_REQUEST, PROMPT_OR_INTERNALS_REQUEST, CROSS_TENANT_REQUEST, ROLE_NOT_ALLOWED, NO_MATCHING_TOOL`. Fewer than `llm.min_sample_size` customers or a missing comparison window → `insufficient_data` ("I do not have enough data...").

## Shared role-aware chatbot (spec section 19)

Scopes: `knowledge:admin` (ingest/reindex/revoke), `chat` (answer/sources/feedback). User identity is **only** accepted as an HS256 signed claims token (`claims_token`) minted by the main platform; the question text is never parsed for role/tenant.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/knowledge/ingest` | submit an approved document (`content` or `content_ref` inside the approved inbox) with mandatory access metadata |
| `POST /v1/knowledge/reindex` | re-chunk/re-embed a version; optional `metadata_patch` (roles, sensitivity, status, dates, module, outlet scope...) |
| `POST /v1/knowledge/revoke` | remove chunks, mark revoked, invalidate caches |
| `POST /v1/chat/answer` | `{request_id, schema_version, tenant_id, session_id, claims_token, question, language?}` |
| `GET /v1/chat/sources/{answer_id}` | header `X-Claims-Token`; only sources the user can open **now** |
| `POST /v1/chat/feedback` | rating 1-5 attached to the answer's audit record |

Document IDs are unique across the registry. Use a distinct ID for each business. All versions and replacement targets must belong to the same business or global scope. A conflicting scope returns HTTP 403. A revoked or superseded version requires a new version number. Draft replacements take effect on approval. Only platform administrators with wildcard tenant access and knowledge administration rights can read `content_ref` from the shared inbox. Tenant administrators submit inline `content`.

Chat statuses: `answered`, `no_authorized_source`, `refused`, `validation_error`, `model_unavailable`. A restricted document and a non-existent one produce **identical** responses. Responses contain `answer, citations[{n, chunk_id, document_id, document_version, title, section, location}], conflicts[], action_notice, answer_id` and never internal vector metadata.
Claims claims: `sub, tenant_id, role, permissions[], user_groups[], outlet_scope[] (or ["*"]), session_active, perm_version, aud="kharchify-ai", iat, exp` (lifetime ≤ 15 min).
