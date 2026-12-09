<div align="center">

# Kharchify · Loyalty Intelligence

**Customer retention, menu forecasts and role-aware answers in one FastAPI service**

![Python](https://img.shields.io/badge/Python-3.11%2B-2563eb?style=flat-square) ![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-087f73?style=flat-square) ![Tests](https://img.shields.io/badge/Local_tests-231_passed-166534?style=flat-square) ![API](https://img.shields.io/badge/API-v1.0-475569?style=flat-square)

[Run the demo](#run-the-demo) · [API reference](docs/api_spec.md) · [Architecture](docs/architecture.md) · [Evaluation](docs/evaluation_and_experiments.md)

</div>

## How much should the kitchen prepare?

The sample restaurant sold **2,192 units** across **129 dishes** from 21 October to 17 November 2026. To estimate demand for each upcoming day, the service compares four methods against past sales and selects the strongest one on the backtest.

| Forecast method | Weighted absolute percentage error |
| --- | ---: |
| Overall daily average | 16.78% |
| Trailing seven-day average | 16.94% |
| Adjusted weekday average | 9.23% |
| **Weekday average** | **6.81%** |

```mermaid
xychart-beta
    title "Expected menu demand · 18–24 November 2026"
    x-axis [Wed, Thu, Fri, Sat, Sun, Mon, Tue]
    y-axis "Units" 0 --> 100
    bar [70.5, 72.8, 68.0, 99.8, 99.2, 72.8, 65.0]
```

The selected method reduced error by **59.42%** versus the overall average across 15 one-day forecasts. The sample covers just 29 days, so holiday and promotional effects remain untested. [Inspect the full report](docs/examples/menu_report_sample_data.json)

## Run the demo

From the repository root, use Python 3.11 or later. The sample report runs locally without an API key.

```bash
python -m pip install -e ".[dev]"
python scripts/menu_report.py --events data/samples/events --tenant tenant_csv_demo --as-of 2026-11-18T00:00:00Z
```

To explore the endpoints, run `python -m uvicorn src.api.app:create_app --factory --port 8080` and open [Swagger UI](http://127.0.0.1:8080/docs). Try `GET /health` first. Protected endpoints require the service credentials described below.

## What reviewers can verify

| Question | Implementation | Evidence |
| --- | --- | --- |
| Who might stop visiting? | Customer segments and calibrated churn scores | [Churn model card](docs/model_cards/churn.md) |
| Which reward fits a customer? | Eligibility filters and reward ranking | [Ranking logic](docs/model_cards/reward_ranker.md) |
| Did a campaign change behavior? | Audience scores and uplift estimates | [Campaign evaluation](docs/model_cards/campaign_models.md) |
| Can staff see another business’s guide? | Tenant and role checks before and after retrieval | [Access tests](tests/test_chatbot.py) |

> The service recommends actions. Kharchify controls wallets, discounts, consent and campaign execution. Customer models use synthetic evaluation data. The menu demo uses aggregate sales.

## Before deployment

Use one service process per data directory. The chatbot reserves each document ID for one business or the global scope. For tenant-specific guides, use unique IDs such as `tenant_demo-refunds` and submit inline text. Shared inbox references require platform administrator access. If an existing registry contains versions owned by different businesses under the same ID, back it up and reconcile those IDs before startup.

The included sales files support menu analytics. Customer model evaluations use synthetic data. Real customer validation and main-team integration acceptance remain pending.

## Training and local API setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -p no:warnings                    # run the full test suite

python scripts/generate_synthetic_data.py --customers 1200          # fake data -> data/synthetic/
python scripts/train.py --events data/synthetic --tenant tenant_demo --as-of 2026-11-20T12:00:00Z
python scripts/release.py list --tenant tenant_demo
python scripts/release.py shadow --tenant tenant_demo --model churn_h30 --version <version>
python scripts/release.py production --tenant tenant_demo --model churn_h30 --version <version> --approved-by you@kharchify

export KHARCHIFY_ML_SERVICE_TOKENS='{"dev-token":{"service":"core","tenants":["tenant_demo"],"scopes":["chat","knowledge:admin"]}}'
export KHARCHIFY_CLAIMS_SECRETS='change-me-long-random'
uvicorn src.api.app:create_app --factory --port 8080           # docs at http://localhost:8080/docs
```
Docker: `docker build -t kharchify-ai-ml . && docker run -p 8080:8080 --env-file .env kharchify-ai-ml`.
Configuration: `configs/default.yaml` (thresholds) and `.env.example` (environment names). Secrets come from the environment only.

## Working with your `sales.csv` and `dishes.csv`

The two files are in `data/samples/`. They contain **daily item sales only (no customers or orders)**, so the project now has an item-level path alongside the customer-level one. Findings and limits: `docs/data_findings_sales_dishes.md`.

```bash
python scripts/import_sales_csv.py --dishes data/samples/dishes.csv --sales data/samples/sales.csv --tenant tenant_csv_demo --out data/samples/events/tenant_csv_demo.jsonl
python scripts/menu_report.py --events data/samples/events --tenant tenant_csv_demo --as-of 2026-11-18T00:00:00Z

export KHARCHIFY_ML_DATA_DIR=$PWD/data/samples/events          # the service replays <tenant>.jsonl at start
export KHARCHIFY_ML_SERVICE_TOKENS='{"dev":{"service":"core","tenants":["tenant_csv_demo"]}}'
uvicorn src.api.app:create_app --factory --port 8080
curl -s -X POST localhost:8080/v1/menu/forecast -H 'Authorization: Bearer dev' -H 'Content-Type: application/json' \
  -d '{"request_id":"r1","schema_version":"1.0","tenant_id":"tenant_csv_demo","as_of":"2026-11-18T00:00:00Z","horizon_days":7}'
```
Because the data ends on 2026-11-17, forecasts without `as_of` return `stale_features` (the service will not forecast forward from old data). Customer-level features (segments, churn, rewards, campaigns) need an order-level export; `GET /v1/ops/data-capabilities/{tenant}` says exactly what to send.

## Endpoint directory

| Capability | Endpoint | Code | Doc |
| --- | --- | --- | --- |
| RFM + lifecycle segments | `POST /v1/segments/score` | `src/models/segmentation.py` | `docs/model_cards/segmentation_rules.md` |
| Churn / inactivity risk | `POST /v1/churn/score` | `src/models/churn.py` | `docs/model_cards/churn.md` |
| Next-best reward ranking | `POST /v1/rewards/rank` | `src/ranking/` | `docs/model_cards/reward_ranker.md` |
| Product & category affinity | `POST /v1/products/affinity` | `src/models/affinity.py` | `docs/model_cards/product_affinity.md` |
| Audience scoring | `POST /v1/campaigns/audience-score` | `src/api/services.py`, `models/campaign.py` | `docs/model_cards/campaign_models.md` |
| Uplift estimate | `POST /v1/campaigns/uplift-estimate` | `src/models/campaign.py` | same |
| Menu performance & demand forecast *(from `sales.csv`/`dishes.csv`)* | `POST /v1/menu/performance`, `POST /v1/menu/forecast` | `src/models/menu_insights.py`, `src/ingestion/csv_adapter.py` | `docs/model_cards/menu_insights.md`, `docs/data_findings_sales_dishes.md` |
| Natural-language insights | `POST /v1/insights/query` | `src/llm/` | `docs/model_cards/insights_assistant.md` |
| Knowledge chatbot | `/v1/knowledge/*`, `/v1/chat/*` | `src/knowledge/` | `docs/model_cards/knowledge_chatbot.md` |
| Health / readiness | `GET /health`, `GET /ready` | `src/api/app.py` | `docs/api_spec.md` |
| Extensions | `/v1/ingest/events`, `/v1/privacy/erase`, `/v1/ops/data-health/{tenant}`, `/metrics` | | |

## Repository layout

```
src/api  src/ingestion  src/features  src/models  src/ranking  src/llm  src/knowledge
src/evaluation  src/monitoring  src/common      # packages named as in spec section 9
schemas/   versioned JSON schemas (events + API)         configs/   thresholds
tests/     contract, tenant, leakage, models, API, chatbot security, evaluation, privacy, ops
scripts/   train, release, evals, schema export, synthetic data, chat eval
docs/      data contract, API spec, OpenAPI, feature catalogue, model cards, runbook, security, integration, benchmark, traceability
artifacts/ model registry (manifest.json + versioned artifacts; large binaries belong in approved artifact storage)
```

## Design decisions worth knowing

* **Honest gates, not forced answers.** Below a data gate the service returns `insufficient_data` (or an explicit uncalibrated rule baseline); stale data returns `stale_features`; a classifier ships only if it beats the baseline; uplift is only estimated from a valid randomized design.
* **Point-in-time features.** Every snapshot uses only data available at its timestamp; a leakage test (with a negative control) enforces it.
* **Authorization never depends on the model.** The chatbot filters by trusted, signed context before retrieval and re-checks after it; prompts cannot change roles, tenants or filters.
* **Per-tenant models; no cross-tenant training.**

## Limitations and what is NOT verified

* All performance numbers in this repo come from **synthetic data**. Nothing here says how the models will perform on real Kharchify data. Phase 0 (mapping the real schema) and a pilot are required.
* The store, vector index, rate limiter and caches are **in-memory, single process**; production needs a database, vector store and shared cache behind the same interfaces (`docs/integration_guide.md §5`).
* The chatbot's default embedder is a deterministic hashing embedder (good for SOP-style text, weaker semantically); swap in a semantic model for production. docx/PDF parsing is expected upstream (markdown/text/HTML supported).
* The optional LLM adapters (insights planner/composer, chatbot composer) are written but **not exercised against a live API** here; default behaviour is deterministic and fully tested.
* The chatbot role/module policy in the config is the spec's *example*; Kharchify must finalise it.
* Retention and unlearning windows in the docs are **proposals** pending your confirmation.

See `docs/spec_traceability.md` for the section-by-section status and `docs/integration_guide.md §0` for decisions needed from the main team.
