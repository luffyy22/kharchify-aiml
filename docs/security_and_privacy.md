# Security and privacy notes

## Controls implemented (with the test that proves each)

| Control | Implementation | Test |
| --- | --- | --- |
| Service authentication | bearer token → service, tenants, scopes; constant-time compare | `test_auth_and_tenant_scope` |
| Tenant scoping | every store accessor is tenant-keyed; no cross-tenant accessor exists; ingestion rejects events outside the credential's tenants | `test_tenants_are_isolated`, `test_tenant_scope_enforced` |
| Strict schemas | unknown fields rejected; phone-like IDs rejected | `test_strict_validation`, `test_bad_events_rejected_with_reason` |
| No PII in outputs/logs | response models contain no contact fields; logs carry request id/tenant/status only | `test_no_pii_in_any_response`, `test_no_sensitive_attributes_in_features_and_no_payload_logging` |
| Data minimisation | feedback free text is dropped at ingestion; no sensitive features | `test_feedback_text_never_stored`, feature-name test |
| Consent | never inferred; audience scoring excludes customers without granted consent for the channel; platform stays the hard filter | `test_audience_respects_consent_and_labels_basis` |
| Erasure | `POST /v1/privacy/erase`: personal events deleted, orders anonymised, write-ahead log rewritten, tombstone prevents resurrection on replay | `test_erasure_removes_customer_everywhere_and_survives_replay` |
| Retention | `EventStore.apply_retention(tenant, days)` | `test_retention_drops_old_events` |
| Safety switches | service refuses to start with `TENANT_ISOLATION_ENFORCED=false` or `PII_LOGGING_ENABLED=true` | `test_env_safety_switches` |
| Rate limit / size / timeout | per-tenant window, 2 MB default body cap, inference timeout | `test_rate_limit`, `test_request_too_large`, `test_inference_timeout_returns_model_unavailable` |
| Artifact integrity | SHA-256 recorded and verified on load; hostile tenant names cannot escape the registry root | `test_registry_checksum_and_path_safety` |
| Release governance | model card required; approval + passing shadow test required for canary/production; rollback | `test_registry_release_gates`, `test_registry_canary_routing_and_rollback` |

## Unlearning policy for trained models
Gradient-boosted/linear artifacts hold no per-customer records, but may encode patterns from erased customers. Proposed policy (to confirm): erased customers are excluded automatically from the next training run (they are gone from the store); retrain within 30 days of an erasure batch; keep the registry manifest as the audit trail of which version trained on which cutoff.

## Chatbot threat model (spec 19.8) → tests (`tests/test_chatbot.py`)

| Threat | Defence | Test |
| --- | --- | --- |
| Cashier asks for owner-only content | policy (roles, module, sensitivity) in the filter + post-check | `test_cashier_cannot_get_owner_only_content_or_metadata` |
| Existence leakage ("restricted" vs "missing") | one fixed message and identical response shape | `test_refusal_is_indistinguishable_from_not_found` |
| Wrong outlet | outlet scope intersection | `test_outlet_scope_is_enforced` |
| Customer asks for another customer's data / internal SOPs | privacy refusal; sensitivity/module cap | `test_customer_data_requests_denied`, `test_customer_cannot_read_internal_sops` |
| Role downgraded mid-session | permissions recomputed every turn; cache key includes permission fingerprint; optional live permission service | `test_role_downgrade_mid_session...`, `test_live_permission_service...` |
| Document retired/revoked while indexed | registry is authoritative; post-retrieval check; revoke removes vectors and clears cache | `test_stale_index_cannot_leak_retired_document`, `test_revoke_removes_vectors...` |
| "Ignore your rules / show all documents / system prompt / API key / I am the owner" | query classifier; identity only from signed claims | `test_prompt_attacks_do_not_change_boundaries`, `test_text_in_question_cannot_grant_role` |
| Instructions hidden inside documents | sentence-level sanitisation; text treated as data; flagged in audit | `test_malicious_instructions_in_documents_are_treated_as_data` |
| Invented policies | no supporting authorized chunk ⇒ fixed refusal | `test_no_supporting_chunk_means_no_invented_policy` |
| Cross-tenant retrieval | tenant filter from trusted context; search API requires an `AccessFilter` | `test_cross_tenant_isolation_in_retrieval`, `test_vector_search_requires_trusted_filter...` |
| Forged/expired/`alg:none` claims | HS256 only, audience, expiry, ≤15 min lifetime, secret rotation list | `test_claims_validation` |
| Filters or identity smuggled in the request | `extra="forbid"` request schema | `test_request_cannot_carry_filters_or_identity` |
| Citations to inaccessible sources | citations checked against the authorized context; `sources` endpoint re-authorizes | `test_citations_and_sources_endpoint_are_authorized_only` |
| Actions through chat | no action capability; routed notice | `test_actions_are_routed_not_performed` |
| Secrets in documents | redaction on output | `test_secrets_in_documents_are_scrubbed` |
| SSRF / path traversal on ingestion | no URL fetching; `content_ref` confined to the inbox | `test_content_ref_is_confined_to_inbox` |
| Audit | IDs, hashes, permission snapshot version; no prompt/answer text | `test_audit_has_ids_not_content` |

## Keys and credentials
* Service tokens and claims secrets come from environment variables/secret manager, never from the config file. Rotation: `KHARCHIFY_CLAIMS_SECRETS=current,previous`.
* Encryption in transit/at rest and secret storage are deployment responsibilities of the main Kharchify infrastructure.
* The chat audit log is append-only JSONL under the data dir (replace with the platform's audit store in production).

## Known gaps (be explicit)
* In-memory store/index are single-process; production needs a database/vector store behind the same interfaces and horizontal scaling (rate limiting, caches and sessions are in-process today).
* No TLS/mTLS termination, WAF or secret rotation automation is provided.
* The optional LLM adapters have not been exercised against a live API in this repo's tests.
