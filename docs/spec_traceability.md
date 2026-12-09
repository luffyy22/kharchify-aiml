# Traceability: specification → implementation

Status: **Done** (implemented and tested), **Needs input** (needs Kharchify decisions/data), **Partial** (explicit gap).

| Spec section | Requirement | Status | Where |
| --- | --- | --- | --- |
| 0 Scope boundary | advisory only, no execution capability, tenant isolation, no raw PII, platform stays authority | Done | no write APIs; `tests/test_api.py::test_no_pii_in_any_response`, tenant tests |
| 1 Outputs | segments, churn, reward ranking, product affinity, audience/uplift, insights, chatbot | Done | `src/models`, `src/ranking`, `src/llm`, `src/knowledge` |
| 2 Benchmark | Reelo/Petpooja comparison | Done (copied; not re-verified) | `docs/benchmark_reelo_petpooja.md` |
| 3 Boundary & flow | ingest → features → models → API with statuses | Done | `docs/architecture.md` |
| 4 Data contract | entities, envelope, UTC, dedupe, late data, refunds, consent, tokenised IDs | Done | `src/ingestion/contracts.py`, `schemas/` |
| 4.1 Quality rules | validation, quarantine, dead letters, late arrivals | Done | `ingestion/pipeline.py`, `quality.py` |
| 4.2 Minimum history | descriptive vs predictive gates | Done | `ingestion/quality.py`, config gates |
| 5.1 Segmentation | RFM + lifecycle, reasons, thin-history handling | Done | `models/segmentation.py` |
| 5.2 Churn | labels, splits, baseline, calibration, reasons, gates | Done | `models/churn.py` |
| 5.3 Reward ranking | supplied candidates, filters, reasons, caveats | Done | `ranking/` |
| 5.4 Product affinity | popularity/co-occurrence/recency, availability, CF gate | Done | `models/affinity.py` |
| 5.5 Campaign & uplift | propensity vs uplift, validity gate, ITT, CI | Done | `models/campaign.py` |
| 5.6 NL insights | allow-listed tools, grounding, refusals | Done | `src/llm/` |
| 6 Build order | rules → baselines → ML → uplift gated | Done | gates in config |
| 7.1–7.4 Workflows | scoring, reward, campaign, retraining/release | Done | `training.py`, `registry.py`, `scripts/` |
| 8 API contracts | endpoints, statuses, versions, pagination, rate limits | Done | `src/api/`, `docs/api_spec.md` |
| 9 Repo & handoff | separate repo layout, Docker, CI, schemas, OpenAPI, model cards, runbook, env config | Done | repo root, `.github/workflows/ci.yml`, `.env.example` |
| 10 / 10.1 Evaluation & experiments | baselines, time splits, calibration, subgroup, power, guardrails | Done on synthetic data; **real results need real data** | `src/evaluation/` |
| 11 Privacy & security | tokenised IDs, consent, minimisation, erasure, retention, no payload logging | Done; unlearning window + retention numbers **need confirmation** | `docs/security_and_privacy.md` |
| 12 Monitoring | freshness, volume, drift, calibration, latency, cost, security counters, rollback trigger | Done (in-process metrics; dashboards are the platform's) | `src/monitoring/`, `docs/runbook.md` |
| 13 Phases / backlog | P0–P2 items | Phases 1–5 built; **Phase 0 (schema discovery) needs Kharchify** | `docs/data_contract.md` mapping table |
| 14 Test plan | contract, tenant, integrity, leakage (+negative control), cold start, robustness, safety, performance, release | Done (186+ tests) | `tests/` |
| 15 KPIs | all eight metrics | Done (recommendation acceptance needs platform events) | `evaluation/kpis.py` |
| 16 Decisions needed | list for the main team | Needs input | `docs/integration_guide.md §0` |
| 17 Acceptance checklist | see below | Partial: "main team contract tests/acceptance" is theirs | below |
| 19 Chatbot | pipeline steps 1–13, RBAC, behaviour rules, data model, APIs, 19.8 tests | Done; role policy **needs Kharchify**; semantic embedder, persistent vector DB, live data tools, docx/pdf parsing = **Partial** | `src/knowledge/`, `tests/test_chatbot.py` |

## Section 17 checklist
| Item | Status |
| --- | --- |
| Separate repo builds reproducibly and passes CI | Done locally (CI file provided; not yet run on your CI) |
| Schemas, API contracts, sample payloads documented and versioned | Done |
| Predictions include model version, timestamp, freshness, confidence/quality | Done |
| Tenant-scoped, pseudonymous, no leakage | Done |
| Baseline comparisons and time-based holdout documented | Done (synthetic) |
| Low-data, stale-data, model-unavailable fallbacks | Done |
| No execution capability | Done |
| Model cards, feature catalogue, runbook, security notes, integration guide | Done |
| Main team contract tests and acceptance | **Pending (main team)** |

## Extensions added beyond the specification (driven by the supplied `sales.csv` / `dishes.csv`)

| Addition | Why | Where | Tests |
| --- | --- | --- | --- |
| `item_sales_daily` event stream, optional menu `price` | the files hold aggregate item sales without orders or customers | `ingestion/contracts.py`, `store.py` | `tests/test_item_sales.py` |
| CSV import adapter + script | validated, idempotent conversion of the two files; never invents customers/orders | `ingestion/csv_adapter.py`, `scripts/import_sales_csv.py` | same |
| Menu performance, weekday pattern, demand forecast with baseline gate | the only analytics the supplied data can honestly support | `models/menu_insights.py`, `POST /v1/menu/*` | same (checked against independent pandas numbers) |
| Popularity fallback for product recommendations from item sales | personalised affinity needs customers; popularity does not | `models/affinity.py` | same |
| Item questions in the insights assistant | best sellers, revenue by category, busiest weekday, grounded | `llm/tools.py`, `llm/planner.py` | `GOLDEN_MENU_CASES` |
| Data capabilities report, item-sales health monitors | tells the team what the data unlocks and what to export next | `ingestion/quality.py`, `monitoring/quality.py`, `/v1/ops/data-capabilities` | same |
