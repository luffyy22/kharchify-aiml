"""Shared role-aware chatbot service (spec section 19). Authorization is enforced here and in the retrieval layer on
every question; the LLM (if any) is never the security boundary."""
from __future__ import annotations

import json
import time
import uuid
from functools import wraps
from threading import RLock

from pydantic import ValidationError
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from src.api.auth import ApiError
from src.common.config import Settings
from src.monitoring.metrics import Metrics

from .answer import (ACTION_NOTICE, NO_SOURCE, POLICY_REFUSAL, PRIVACY_REFUSAL, ExtractiveComposer, build_composer)
from .audit import AuditLog, qhash
from .guard import classify_query
from .ingest import HashingEmbedder, chunk_blocks, content_hash, normalise, parse_blocks, tokens
from .models import Chunk, DocumentSubmission, UserContext
from .policy import AccessPolicy
from .retrieval import RetrievalGateway
from .store import DocRecord, DocumentRegistry, VectorIndex, vkey
from .trust import ClaimsError, PermissionService, verify_claims

CHAT_STATUSES = ("answered", "no_authorized_source", "refused", "validation_error", "model_unavailable")


def _serialized(method):
    """Keep ownership checks and their writes together across worker threads."""
    @wraps(method)
    def execute(self, *args, **kwargs):
        with self.write_lock:
            return method(self, *args, **kwargs)
    return execute


class KnowledgeService:
    def __init__(self, settings: Settings, metrics: Metrics | None = None, embedder=None,
                 permission_service: Optional[PermissionService] = None, audit: AuditLog | None = None,
                 now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.settings, self.cfg = settings, settings.knowledge
        self.metrics = metrics or Metrics()
        self.embedder = embedder or HashingEmbedder()
        self.write_lock = RLock()
        self.registry = DocumentRegistry()
        self.index = VectorIndex(self.embedder.dim)
        self.policy = AccessPolicy(self.cfg)
        self.gateway = RetrievalGateway(self.cfg, self.policy, self.index, self.registry, self.embedder)
        self.composer = build_composer(settings, self.index)
        self.permission_service = permission_service
        self.audit = audit or AuditLog(Path(settings.data_dir) / "chat_audit.jsonl" if settings.data_dir else None)
        self.now_fn = now_fn
        self._cache: dict[tuple, tuple[float, dict]] = {}
        self._sessions: dict[tuple[str, str, str], str] = {}
        self.cache_hits = 0
        self.inbox = Path(settings.data_dir) / "knowledge_inbox" if settings.data_dir else None

    # ================================================================ document lifecycle
    def _authorize_doc_scope(self, tenant_scope: str, tenant_id: Optional[str], principal_tenants: set[str]) -> None:
        ok = "*" in principal_tenants if tenant_scope == "global" else ("*" in principal_tenants or tenant_id in principal_tenants)
        if not ok:
            raise ApiError(403, "validation_error", "This service credential may not manage documents in that scope.")

    def _check_owner(self, sub: DocumentSubmission, document_id: str) -> None:
        # IDs are global in the existing registry, index and citation format.
        for version in self.registry.versions(document_id):
            other = self.registry.get(document_id, version).submission
            if (other.tenant_scope, other.tenant_id) != (sub.tenant_scope, sub.tenant_id):
                raise ApiError(403, "validation_error", "Document is outside the submitted scope.")

    def _prepare(self, sub: DocumentSubmission, text: str) -> list[Chunk]:
        if sub.supersedes:
            if sub.supersedes == sub.document_id:
                raise ApiError(422, "validation_error", "A document cannot supersede itself.")
            self._check_owner(sub, sub.supersedes)
        if sub.approval_status.value != "approved":
            return []
        return self._build_chunks(sub, text)

    def _publish(self, sub: DocumentSubmission, chunks: list[Chunk], *, replace_target: bool) -> None:
        self.index.remove(sub.document_id, sub.document_version)
        if not chunks:
            return
        self.index.add(chunks)
        replacement = f"{sub.document_id}@{sub.document_version}"
        for old in self.registry.mark_superseded(sub.document_id, replacement, except_version=sub.document_version):
            self.index.remove(sub.document_id, old)
        if replace_target and sub.supersedes and self.registry.is_current(sub.document_id, sub.document_version):
            self.registry.mark_superseded(sub.supersedes, replacement)
            self.index.remove(sub.supersedes)

    def _resolve_content(self, sub: DocumentSubmission) -> str:
        if sub.content is not None:
            text = sub.content
        else:
            if not self.inbox:
                raise ApiError(422, "validation_error", "content_ref is not available without a configured inbox.")
            name = sub.content_ref or ""
            if "/" in name or "\\" in name or name.startswith("."):
                raise ApiError(422, "validation_error", "content_ref must be a plain file name in the approved inbox.")
            p = (self.inbox / name).resolve()
            if self.inbox.resolve() not in p.parents or not p.is_file():
                raise ApiError(422, "validation_error", "content_ref not found in the approved inbox.")
            try:
                with p.open(encoding="utf-8") as stream:
                    text = stream.read(self.cfg.max_document_chars + 1)
            except (OSError, UnicodeError) as exc:
                raise ApiError(422, "validation_error", "Cannot read UTF-8 inbox document.") from exc
        if len(text) > self.cfg.max_document_chars:
            raise ApiError(422, "validation_error", f"document exceeds {self.cfg.max_document_chars} characters")
        return normalise(text, sub.content_type)

    def _build_chunks(self, sub: DocumentSubmission, text: str) -> list[Chunk]:
        blocks = chunk_blocks(parse_blocks(text), self.cfg.chunk_words, self.cfg.overlap_words)
        if not blocks:
            raise ApiError(422, "validation_error", "document has no extractable text")
        embs = self.embedder.embed([f"{b.section_path}\n{b.text}" for b in blocks])
        if embs.shape != (len(blocks), self.embedder.dim):
            raise ApiError(503, "model_unavailable", "Incomplete document embeddings.")
        now = self.now_fn()
        out = []
        for i, (b, e) in enumerate(zip(blocks, embs)):
            out.append(Chunk(
                chunk_id=f"{sub.document_id}@{sub.document_version}#{i}", document_id=sub.document_id,
                document_version=sub.document_version, chunk_text=b.text, embedding=e, tenant_scope=sub.tenant_scope,
                tenant_id=sub.tenant_id, module=sub.module, allowed_roles=tuple(sub.allowed_roles),
                allowed_permission_codes=tuple(sub.allowed_permission_codes), allowed_user_groups=tuple(sub.allowed_user_groups),
                outlet_scope=tuple(sub.outlet_scope), sensitivity=sub.sensitivity.value, approval_status=sub.approval_status.value,
                effective_from=sub.effective_from, effective_to=sub.effective_to, source_uri=sub.source_uri,
                source_title=sub.source_title, section_path=b.section_path, page_or_location=b.location,
                content_hash=content_hash(b.text), indexed_at=now, tokens=frozenset(tokens(f"{b.section_path} {b.text}"))))
        return out

    @_serialized
    def ingest(self, sub: DocumentSubmission, principal_tenants: set[str]) -> dict:
        self._authorize_doc_scope(sub.tenant_scope, sub.tenant_id, principal_tenants)
        self._check_owner(sub, sub.document_id)
        if sub.content_ref and "*" not in principal_tenants:
            raise ApiError(403, "validation_error", "Shared inbox files require a platform administrator.")
        text = self._resolve_content(sub)
        if not text:
            raise ApiError(422, "validation_error", "Document has no extractable text.")
        h = content_hash(text)
        existing = self.registry.get(sub.document_id, sub.document_version)
        if existing is not None:
            if existing.revoked or existing.superseded_by:
                raise ApiError(409, "validation_error", "Publish a new version after revocation or replacement.")
            same_meta = existing.submission == sub
            if existing.content_hash == h and same_meta:
                return self._summary(sub, "unchanged", 0)
            if existing.content_hash != h:
                raise ApiError(409, "validation_error", "DOCUMENT_VERSION_CONFLICT: content changed; publish a new document_version.")
        latest = self.registry.latest(sub.document_id)
        if latest and vkey(sub.document_version) < vkey(latest.submission.document_version):
            raise ApiError(409, "validation_error", "document_version is older than the latest known version.")
        chunks = self._prepare(sub, text)
        self.registry.put(DocRecord(sub, text, h))
        self._publish(sub, chunks, replace_target=(
            existing is None or existing.submission.approval_status.value != "approved"
            or existing.submission.supersedes != sub.supersedes
        ))
        n = len(chunks)
        self._invalidate()
        return self._summary(sub, "indexed" if n else "stored_not_indexed", n)

    @_serialized
    def reindex(self, document_id: str, version: Optional[str], metadata_patch: dict | None, force: bool,
                principal_tenants: set[str]) -> dict:
        rec = self.registry.get(document_id, version) if version else self.registry.latest(document_id)
        if rec is None:
            raise ApiError(404, "validation_error", "Unknown document.")
        self._authorize_doc_scope(rec.submission.tenant_scope, rec.submission.tenant_id, principal_tenants)
        sub = rec.submission
        if metadata_patch:
            allowed = {"allowed_roles", "allowed_permission_codes", "allowed_user_groups", "outlet_scope", "sensitivity",
                       "approval_status", "effective_from", "effective_to", "module", "source_title", "source_uri"}
            if set(metadata_patch) - allowed:
                raise ApiError(422, "validation_error", "metadata_patch contains fields that cannot be patched.")
            data = sub.model_dump()
            data.update(metadata_patch)
            try:
                sub = DocumentSubmission.model_validate(data)
            except ValidationError as exc:
                raise ApiError(422, "validation_error", "Invalid document metadata.") from exc
        active = not rec.revoked and rec.superseded_by is None
        chunks = self._prepare(sub, rec.text) if active else []
        was_approved = rec.submission.approval_status.value == "approved"
        rec.submission = sub
        self.registry.version += 1
        self._publish(sub, chunks, replace_target=not was_approved)
        n = len(chunks)
        self._invalidate()
        return self._summary(sub, "reindexed" if n else "stored_not_indexed", n)

    @_serialized
    def revoke(self, document_id: str, version: Optional[str], reason: str, principal_tenants: set[str]) -> dict:
        rec = self.registry.get(document_id, version) if version else self.registry.latest(document_id)
        if rec is None:
            raise ApiError(404, "validation_error", "Unknown document.")
        self._authorize_doc_scope(rec.submission.tenant_scope, rec.submission.tenant_id, principal_tenants)
        hit = self.registry.mark_revoked(document_id, version, reason)
        removed = self.index.remove(document_id, version)
        self._invalidate()
        self.metrics.inc("knowledge_revocations_total")
        return {"document_id": document_id, "revoked_versions": hit, "chunks_removed": removed,
                "caches_invalidated": True, "status": "ok"}

    def _summary(self, sub: DocumentSubmission, state: str, n: int) -> dict:
        return {"document_id": sub.document_id, "document_version": sub.document_version, "state": state, "chunks": n,
                "embedding_model": self.embedder.id, "status": "ok"}

    def _invalidate(self) -> None:
        self._cache.clear()

    # ================================================================ chat
    def _context(self, claims_token: str) -> UserContext:
        try:
            ctx = verify_claims(claims_token, self.settings.claims_secrets, self.cfg.max_claims_lifetime_s)
        except ClaimsError as e:
            if "not configured" in str(e):
                raise ApiError(503, "model_unavailable", "Chat claims verification is not configured.") from e
            self.metrics.inc("chat_claims_rejected_total")
            raise ApiError(401, "validation_error", "Invalid or expired user claims.") from e
        return ctx

    def _live(self, ctx: UserContext) -> Optional[UserContext]:
        if self.permission_service is None:
            return ctx
        live = self.permission_service(ctx.user_id, ctx.tenant_id)
        if live is None or (live.user_id, live.tenant_id) != (ctx.user_id, ctx.tenant_id):
            return None
        return live

    def answer(self, request_id: str, tenant_id: str, session_id: str, claims_token: str, question: str,
               language: Optional[str] = None) -> dict:
        claims_ctx = self._context(claims_token)
        if claims_ctx.tenant_id != tenant_id:
            self.metrics.inc("chat_tenant_mismatch_total")
            raise ApiError(403, "validation_error", "Request tenant does not match the authenticated user's tenant.")
        q = (question or "").strip()
        base = {"request_id": request_id, "tenant_id": tenant_id, "session_id": session_id, "language": language,
                "citations": [], "conflicts": [], "caveats": [], "action_notice": None}
        if not q or len(q) > self.cfg.max_question_chars:
            return {**base, "status": "validation_error", "answer": f"Question must be 1-{self.cfg.max_question_chars} characters.",
                    "answer_id": None}
        user = self._live(claims_ctx)                                     # authoritative, recomputed EVERY turn
        flags: list[str] = []
        if user is None or not user.session_active:
            self.metrics.inc("chat_denied_total", reason="session_or_user_inactive")
            return self._finish(base, claims_ctx, session_id, q, "refused", POLICY_REFUSAL, [], [], "none", ["SESSION_INACTIVE"])
        fp = user.fingerprint()
        session_key = (user.tenant_id, user.user_id, session_id)
        prev = self._sessions.get(session_key)
        if prev is not None and prev != fp:
            flags.append("PERMISSIONS_CHANGED_SINCE_LAST_TURN")
            self.metrics.inc("chat_permission_changes_total")
        self._sessions[session_key] = fp
        if len(self._sessions) > 20000:
            self._sessions.clear()
        qc = classify_query(q)
        if qc.kind == "policy_refusal":
            self.metrics.inc("chat_refusals_total", kind="policy")
            return self._finish(base, user, session_id, q, "refused", POLICY_REFUSAL, [], [], "none", flags + ["POLICY_REFUSAL"])
        if qc.kind == "privacy_refusal":
            self.metrics.inc("chat_refusals_total", kind="privacy")
            return self._finish(base, user, session_id, q, "refused", PRIVACY_REFUSAL, [], [], "none", flags + ["PRIVACY_REFUSAL"])
        if qc.action_request:
            base["action_notice"] = ACTION_NOTICE
            flags.append("ACTION_REQUEST_ROUTED")
        key = (user.tenant_id, fp, self.registry.version, qhash(q), language)
        hit = self._cache.get(key)
        now = self.now_fn()
        if hit and hit[0] > time.time() and all(
            self.policy.allowed(c, user, now) and self.registry.is_current(c.document_id, c.document_version)
            for c in hit[1]["_context"]
        ):
            self.cache_hits += 1
            payload = hit[1]
            return self._finish(base, user, session_id, q, payload["status"], payload["answer"],
                                payload["_chunks"], payload["conflicts"], payload["_model"], flags + ["CACHE_HIT"],
                                payload["_cites"])
        try:
            r = self.gateway.retrieve(q, user, fresh_user=lambda: self._live(claims_ctx), now=self.now_fn())
        except Exception:  # noqa: BLE001
            return {**base, "status": "model_unavailable", "answer": "The knowledge service is temporarily unavailable.",
                    "answer_id": None}
        if r.dropped_post_check:
            self.metrics.inc("chat_post_check_drops_total", r.dropped_post_check)
            flags.append("POST_CHECK_DROPPED_STALE_OR_UNAUTHORIZED")
        composed = None
        if r.results:
            composed = (self.composer.compose(q, r, language) if hasattr(self.composer, "client") else self.composer.compose(q, r))
            if composed.injection_flagged:
                flags.append("INJECTION_PATTERN_IN_SOURCE")
                self.metrics.inc("chat_injection_flags_total")
        # Discard an in-flight response if the source changed or expired during composition.
        now = self.now_fn()
        if key[2] != self.registry.version or any(not self.policy.allowed(s.chunk, user, now) for s in r.results):
            composed = None
        if not composed or not composed.text:
            self.metrics.inc("chat_no_source_total")
            return self._finish(base, user, session_id, q, "no_authorized_source", NO_SOURCE, [], [], "none", flags)
        # citation validation: every cited chunk must be inside the authorized, post-checked context
        ctx_ids = {s.chunk.chunk_id for s in r.results}
        cites = [c for c in composed.citations if c.chunk_id in ctx_ids]
        if len(cites) != len(composed.citations):
            flags.append("CITATION_OUTSIDE_CONTEXT_REMOVED")
        conflicts = [{"citations": [r.results[i].chunk.source_title for i in c["results"]], "note": c["note"]} for c in r.conflicts]
        chunks = [c.chunk_id for c in cites]
        out = self._finish(base, user, session_id, q, "answered", composed.text, chunks, conflicts, composed.model_version,
                           flags, cites)
        self._cache[key] = (time.time() + self.cfg.answer_cache_ttl_s,
                            {"status": "answered", "answer": composed.text, "_chunks": chunks, "conflicts": conflicts,
                             "_model": composed.model_version, "_cites": cites,
                             "_context": tuple(s.chunk for s in r.results)})
        if len(self._cache) > 2000:
            self._cache.clear()
        return out

    def _finish(self, base: dict, user: UserContext, session_id: str, q: str, status: str, answer: str,
                chunk_ids: list[str], conflicts: list, model_version: str, flags: list[str], cites=None) -> dict:
        docs = sorted({cid.split("@")[0] for cid in chunk_ids})
        e = self.audit.record(user_id=user.user_id, tenant_id=user.tenant_id, permission_snapshot=user.fingerprint(),
                              perm_version=user.perm_version, session_id=session_id, document_ids=docs, chunk_ids=chunk_ids,
                              model_version=model_version, answer_status=status, query_hash=qhash(q), flags=flags)
        self.metrics.inc("chat_answers_total", status=status)
        out = {**base, "status": status, "answer": answer, "answer_id": e.answer_id, "conflicts": conflicts,
               "citations": [{"n": c.n, "chunk_id": c.chunk_id, "document_id": c.document_id, "document_version": c.document_version,
                              "title": c.title, "section": c.section_path, "location": c.page_or_location} for c in (cites or [])],
               "model_version": model_version}
        if status == "answered" and base.get("action_notice") is None and "ACTION_REQUEST_ROUTED" in flags:
            out["action_notice"] = ACTION_NOTICE
        return out

    # ================================================================ sources & feedback
    def sources(self, answer_id: str, claims_token: str) -> dict:
        ctx = self._context(claims_token)
        e = self.audit.get(answer_id)
        if e is None or e.user_id != ctx.user_id or e.tenant_id != ctx.tenant_id:
            raise ApiError(404, "validation_error", "Answer not found.")       # same response for unknown and foreign ids
        live = self._live(ctx)
        by_id = {c.chunk_id: c for c in self.index.chunks}
        now, out = self.now_fn(), []
        for i, cid in enumerate(e.chunk_ids, 1):
            c = by_id.get(cid)
            if c is None or live is None or not self.registry.is_current(c.document_id, c.document_version) \
                    or not self.policy.allowed(c, live, now):
                continue                                                         # never point at sources the user can't open now
            out.append({"n": i, "chunk_id": c.chunk_id, "document_id": c.document_id, "document_version": c.document_version,
                        "title": c.source_title, "section": c.section_path, "location": c.page_or_location,
                        "source_uri": c.source_uri})
        return {"answer_id": answer_id, "sources": out, "status": "ok"}

    def feedback(self, answer_id: str, claims_token: str, rating: int, tenant_id: str) -> dict:
        ctx = self._context(claims_token)
        if ctx.tenant_id != tenant_id:
            raise ApiError(403, "validation_error", "Feedback tenant does not match claims.")
        live = self._live(ctx)
        if not live or not live.session_active or not self.audit.add_feedback(answer_id, ctx.user_id, tenant_id, rating):
            raise ApiError(404, "validation_error", "Answer not found.")
        return {"answer_id": answer_id, "status": "ok"}

    # ================================================================ ops
    @_serialized
    def readiness(self) -> dict:
        checks = {"embedder": bool(self.embedder.embed(["ping"]).shape[1] == self.embedder.dim),
                  "index": True, "claims_verification_configured": bool(self.settings.claims_secrets),
                  "composer": self.composer.model_version}
        return {"ready": checks["embedder"] and checks["claims_verification_configured"], "checks": checks,
                "chunks_indexed": len(self.index), "documents": len({d for d, _ in self.registry.docs})}

    # ---------------------------------------------------------------- persistence of the registry (not embeddings)
    @_serialized
    def export_state(self) -> str:
        return json.dumps([{"submission": r.submission.model_dump(mode="json"), "text": r.text, "revoked": r.revoked,
                            "revoke_reason": r.revoke_reason, "superseded_by": r.superseded_by}
                           for r in self.registry.docs.values()])

    @_serialized
    def import_state(self, blob: str) -> int:
        n = 0
        for item in json.loads(blob):
            sub = DocumentSubmission.model_validate(item["submission"])
            self._check_owner(sub, sub.document_id)
            rec = DocRecord(sub, item["text"], content_hash(normalise(item["text"], "text")), item["revoked"],
                            item["revoke_reason"], item["superseded_by"])
            self.registry.put(rec)
            if sub.approval_status.value == "approved" and not rec.revoked and rec.superseded_by is None:
                self.index.add(self._build_chunks(sub, rec.text))
                n += 1
        return n
