# Architecture and workflows

## Responsibility boundary (spec sections 0 and 3)

```
Kharchify main platform (authority)                     AI/ML service (this repo)
 money, points, wallets, rewards, eligibility,  events  ┌───────────────────────────────────────────┐
 consent enforcement, messaging, campaigns,   ───────►  │ ingestion → feature snapshots → models    │
 auth/roles, UI, document approval                      │ rankers → API (scores / reasons / status) │
        ▲                                               │ chatbot retrieval (permission-filtered)   │
        │  scores, recommendations, insights, answers   └───────────────────────────────────────────┘
        └──────────── advisory only; platform revalidates everything ─────────────────────────────────
```
The code has no capability to execute an action: there are no write APIs to points, wallets, discounts, messages or campaigns, and the chatbot routes action requests to platform workflows.

## Components (`src/`)

| Package | Responsibility |
| --- | --- |
| `common/` | typed config, statuses, reason-code catalogue |
| `ingestion/` | strict contracts, tenant-partitioned point-in-time store, dedupe/quarantine/erasure/retention, quality report |
| `features/` | point-in-time customer snapshots, cached feature service |
| `models/` | segmentation, churn (baseline + calibrated classifier), affinity, campaign response, uplift, registry, training, model cards |
| `ranking/` | reward eligibility filters and ranker |
| `llm/` | allow-listed analytics tools, guard rails, planner/assistant (deterministic by default; optional LLM adapter) |
| `knowledge/` | chatbot: parsing, chunking, embeddings, filtered vector index, policy, retrieval gateway, answer composer, audit |
| `evaluation/` | metrics, leakage checks, fairness/stability, backtests, experiments, KPIs, synthetic data |
| `monitoring/` | metrics, drift (PSI), freshness, data-quality monitors |
| `api/` | FastAPI app, auth, rate limit, timeouts, services |

## Workflows

### 7.1 Customer intelligence
1. Platform exports events (or `POST /v1/ingest/events`). 2. Ingestion validates schema, tenant, IDs, timestamps, duplicates. 3. Features are computed **only from data available at score time**. 4. Segmentation / churn / affinity score eligible customers. 5. Post-processing: data sufficiency, calibration, stale features, model availability → explicit status. 6. API returns scores, reason codes, horizon, freshness, model version. 7. UI shows insights; actions remain separate approved platform workflows.

### 7.2 Reward recommendation
Platform sends candidate reward IDs → service validates schema and feature availability → ranker scores (segment rules, smoothed historical response, category preference, fatigue, cost) → safety filter removes ineligible candidates (supplied eligibility, outlet, dates, budget, cost cap) → returns top-N with reasons and caveats → platform **re-validates** eligibility/budget/consent and decides → outcome events flow back.

### 7.3 Campaign audience & uplift
Platform filters hard eligibility and consent first → service scores propensity (or uplift if a valid model exists) and returns audience distribution and confidence (it also excludes customers without a granted consent record as defence in depth) → platform applies caps/suppression/budget → authorized user approves → delivery/outcome events return → service computes performance and treatment-vs-control uplift only if the design is valid.

### 7.4 Retraining and release
`scripts/train.py` → data-quality + minimum-history gate → leakage fingerprint check → labels → chronological split with embargo ≥ horizon → baseline comparison on validation → calibration → test report + subgroup/fairness + stability → model card → versioned artifact in **staging** with checksum and manifest → shadow comparison vs incumbent → approval-gated promotion (`scripts/release.py`: shadow → canary → production) → monitored; `rollback` returns to the previous version; canary auto-rollback trigger (`should_rollback`).

### 19 Chatbot request path
claims verification → (optional) live permission-service recheck → query classification (policy/privacy refusals, action routing) → **access filter built from trusted context only** → metadata-filtered vector search (filter applied before scoring) → lexical rerank → **post-retrieval re-authorization against live permissions and current document status** → sanitise retrieved text (instructions inside documents are dropped) → extractive (or optionally LLM) answer with citations validated against the authorized context → audit record (IDs/hashes only).

## Fallbacks
| Situation | Behaviour |
| --- | --- |
| thin customer history | `insufficient_data` / `Unknown` or `New` with reason |
| stale source data | `stale_features`, no scores |
| no trained model | explicit rule baseline (churn band, `calibrated:false`) |
| inference timeout | `504 model_unavailable` → platform uses deterministic rules |
| no valid randomized design | no uplift number; `validity_status` explains |
