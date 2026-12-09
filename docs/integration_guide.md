# Integration guide for the main Kharchify team

## 0. Decisions we need from you (spec section 16)
1. Technical contact + read-only data dictionary/schema walkthrough (then complete the mapping table in `docs/data_contract.md`).
2. Canonical definitions: completed order, visit, net sales, refund, customer, outlet, campaign exposure.
3. Pseudonymous customer IDs, consent status and event feeds with tenant scope.
4. Reward-candidate fields and which deterministic eligibility rules the platform enforces.
5. Feedback loop events: assignment, send, delivery, view, click, redemption, order, refund (+ recommendation shown/selected).
6. Serving interface, authentication, deployment target, latency/availability expectations, artifact registry.
7. Retention/deletion obligations; cross-outlet/cross-tenant training (default: **prohibited**).
8. Pilot outlets and approval of the experiment/holdout method.
9. Chatbot: finalise the role/module/sensitivity policy (`configs/default.yaml → knowledge.role_policy`; the shipped table is only the spec's example), the signing secret exchange, and whether to provide a live permission service.

## 0b. If you can only export item-level sales (e.g. CSV)
Use `scripts/import_sales_csv.py` (or send `item_sales_daily` events). You get menu performance, weekday demand, demand forecasts and popularity recommendations. Customer-level capabilities stay off until you add the order-level export; `GET /v1/ops/data-capabilities/{tenant}` returns the exact gaps. See `docs/data_findings_sales_dishes.md`.

## 1. Calling the service
* Create service credentials: `KHARCHIFY_ML_SERVICE_TOKENS={"<token>":{"service":"kharchify-core","tenants":["<tenant>"],"scopes":["chat"]}}`.
* Send events (batch) to `POST /v1/ingest/events` or place JSONL in the data dir and restart (replay). Check `ingest_report` — rejected events carry reasons.
* Call scoring endpoints with `request_id`, `schema_version:"1.0"`, `tenant_id`. Always handle each `status`. Treat `stale_features`, `insufficient_data`, `model_unavailable`, 429 and 504 as "use my own deterministic behaviour".
* **Your platform stays the authority:** re-validate reward eligibility, budget, balance and consent before any action; apply frequency caps and suppression after audience scoring; log assignment **before** sending and keep a randomized holdout when you want uplift.

## 2. Contract tests to run before production
Use `schemas/` and `docs/openapi.json` as the contract; `tests/test_api.py` shows the expected behaviours (auth, 422/400/403/429/504 cases, pagination, statuses). Suggested handoff acceptance: run your own sample payloads against staging and compare with the examples in `docs/api_spec.md`.

## 3. Chatbot integration
1. Index documents with `POST /v1/knowledge/ingest` (needs `knowledge:admin`): mandatory metadata (`allowed_roles`, `module`, `sensitivity`, `approval_status`, tenant scope...); restricted documents also need `allowed_permission_codes`.
2. On every user turn, mint a claims token (HS256, ≤15 min) from **your** authenticated session: `sub, tenant_id, role, permissions, user_groups, outlet_scope, session_active, perm_version, aud="kharchify-ai"`. Never copy role/tenant from the user's message.
3. Call `POST /v1/chat/answer`. Show `answer`, render `citations`, and call `GET /v1/chat/sources/{answer_id}` to open sources.
4. After permission changes or document removal call `reindex`/`revoke`; optionally pass a permission-service callback so the service rechecks live permissions twice per turn.
5. Actions (refund, send campaign, add points...) stay in your workflows with confirmation; the bot only explains.

## 4. Ownership split (spec 19.9)
| AI/ML team (this repo) | Main Kharchify team |
| --- | --- |
| parsing, chunking, embeddings, retrieval, rerank, grounded answers, citation/refusal behaviour, injection defence, evaluation, service APIs, tests, deployment package | chat UI, authentication, roles/permissions source of truth, sessions, document approval lifecycle and admin UI, action workflows, production integration, secrets, infrastructure, monitoring ownership |

## 5. Production hardening checklist (not in this repo)
Persistent database for events/knowledge registry and a real vector store (pgvector/OpenSearch) behind `EventStore`/`VectorIndex` interfaces; shared rate-limit/cache (Redis); TLS/mTLS; secret manager; artifact storage; dashboards/alerts on the metrics above; semantic embedding model for the chatbot; load test at the agreed batch size and p95/throughput targets.
