"""FastAPI application: strict contracts, service auth, tenant scoping, rate limits, timeouts, explicit statuses."""
from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from fastapi import Depends, FastAPI, Header, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

from src.common.config import Settings
from src.ingestion.pipeline import Ingestor
from src.ingestion.store import EventStore
from src.knowledge.models import ChatAnswerRequestBody
from src.knowledge.service import KnowledgeService
from src.models.registry import ModelRegistry
from src.monitoring.metrics import Metrics

from .auth import ApiError, Principal, RateLimiter, authenticate
from .schemas import (API_SCHEMA_VERSION, AudienceScoreRequest, ChatFeedbackRequest, ChurnScoreRequest, PrivacyEraseRequest, IngestRequest,
                      InsightsQueryRequest, KnowledgeIngestRequest, MenuForecastRequest, MenuPerformanceRequest, KnowledgeReindexRequest, KnowledgeRevokeRequest,
                      ProductsAffinityRequest, RewardsRankRequest, SegmentsScoreRequest, UpliftEstimateRequest)
from .services import IntelligenceService

log = logging.getLogger("kharchify_ml")   # logs carry ids/statuses only: never payloads, phones or message text


def create_app(settings: Settings | None = None, store: EventStore | None = None,
               registry: ModelRegistry | None = None, now_fn: Callable[[], datetime] | None = None,
               permission_service=None, embedder=None) -> FastAPI:
    settings = settings or Settings.load()
    store = store or EventStore()
    registry = registry or ModelRegistry(settings.artifact_dir)
    now_fn = now_fn or (lambda: datetime.now(timezone.utc))
    metrics = Metrics()
    ingestor = Ingestor(store, settings, log_dir=settings.data_dir if settings.data_dir else None, now_fn=now_fn)
    svc = IntelligenceService(settings, store, registry, metrics, ingestor, now_fn)
    knowledge = KnowledgeService(settings, metrics, embedder=embedder, permission_service=permission_service, now_fn=now_fn)
    limiter = RateLimiter(settings.api.rate_limit_per_minute)
    timeout_s = settings.inference_timeout_ms / 1000
    state_file = Path(settings.data_dir) / "knowledge_registry.json" if settings.data_dir else None
    if state_file and state_file.exists():
        knowledge.import_state(state_file.read_text(encoding="utf-8"))

    def persist_knowledge() -> None:
        if state_file:
            state_file.parent.mkdir(parents=True, exist_ok=True)
            temp = state_file.with_suffix(f".{uuid.uuid4().hex}.tmp")
            try:
                temp.write_text(knowledge.export_state(), encoding="utf-8")
                temp.replace(state_file)
            finally:
                temp.unlink(missing_ok=True)

    app = FastAPI(title="Kharchify AI/ML Loyalty Intelligence + Knowledge Chatbot", version="1.0.0",
                  description="Advisory scores, recommendations, insights and permission-scoped documentation answers. "
                              "Never mutates points, wallets, rewards, campaigns or messages.")
    app.state.svc, app.state.settings, app.state.store, app.state.registry = svc, settings, store, registry
    app.state.metrics, app.state.ingestor, app.state.knowledge = metrics, ingestor, knowledge
    if ingestor.log_dir and ingestor.log_dir.exists() and any(ingestor.log_dir.glob("*.jsonl")):
        ingestor.replay_log_dir()

    # ------------------------------------------------------------ errors / middleware
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, e: ApiError):
        metrics.inc("responses_total", status=e.status, code=e.http_status)
        return JSONResponse(status_code=e.http_status, content={"request_id": e.request_id, "status": e.status,
                                                               "message": e.message, "errors": e.errors})

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, e: RequestValidationError):
        rid = None
        try:
            rid = (await request.json()).get("request_id")
        except Exception:  # noqa: BLE001
            pass
        errs = [{"loc": [str(x) for x in er["loc"]], "msg": er["msg"], "type": er["type"]} for er in e.errors()]
        metrics.inc("responses_total", status="validation_error", code=422)
        return JSONResponse(status_code=422, content={"request_id": rid, "status": "validation_error",
                                                      "message": "Request failed schema validation.", "errors": errs})

    @app.middleware("http")
    async def _size_and_id(request: Request, call_next):
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > settings.api.max_request_bytes:
            return JSONResponse(status_code=413, content={"status": "validation_error", "message": "Request too large.",
                                                          "errors": [], "request_id": None})
        resp = await call_next(request)
        resp.headers["X-Request-ID"] = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        return resp

    def principal(authorization: Optional[str] = Header(default=None)) -> Principal:
        try:
            return authenticate(settings, authorization)
        except ApiError:
            metrics.inc("auth_failures_total")
            raise

    def prep(tenant_id: str, schema_version: str, request_id: str, p: Principal, endpoint: str,
             scope: str | None = None) -> None:
        if schema_version not in settings.api.supported_schema_versions:
            raise ApiError(400, "unsupported_request", f"schema_version '{schema_version}' is not supported.",
                           request_id=request_id)
        if not p.allows(tenant_id):
            metrics.inc("cross_tenant_denied_total")
            raise ApiError(403, "validation_error", "This service credential may not access the requested tenant.",
                           request_id=request_id)
        if scope and not p.has_scope(scope):
            metrics.inc("scope_denied_total")
            raise ApiError(403, "validation_error", f"This service credential lacks the '{scope}' scope.",
                           request_id=request_id)
        limiter.check(tenant_id)
        metrics.inc("requests_total", endpoint=endpoint)

    def run(endpoint: str, fn, req, p: Principal, scope: str | None = None):
        prep(req.tenant_id, req.schema_version, req.request_id, p, endpoint, scope)
        try:
            with metrics.timer(endpoint):
                out = fn(req)
        except ApiError as e:
            e.request_id = e.request_id or req.request_id
            raise
        metrics.inc("responses_total", status=out.get("status", "ok"), code=200)
        n = len(getattr(req, "customer_ids", []) or [])
        if n:
            metrics.inc("customers_scored_total", n, endpoint=endpoint)
        log.info("request_id=%s tenant=%s endpoint=%s status=%s", req.request_id, req.tenant_id, endpoint, out.get("status"))
        return out

    async def arun(endpoint: str, fn, req, p: Principal, scope: str | None = None, timeout: float | None = None):
        """Run in the thread-pool under the inference timeout. On timeout the platform should use its own rules."""
        try:
            return await asyncio.wait_for(run_in_threadpool(run, endpoint, fn, req, p, scope), timeout or timeout_s)
        except asyncio.TimeoutError:
            metrics.inc("timeouts_total", endpoint=endpoint)
            raise ApiError(504, "model_unavailable", "Inference timed out; use deterministic platform fallbacks.",
                           request_id=req.request_id) from None

    # ------------------------------------------------------------ scoring endpoints
    @app.post("/v1/segments/score")
    async def segments(req: SegmentsScoreRequest, p: Principal = Depends(principal)):
        return await arun("segments", svc.segments, req, p)

    @app.post("/v1/churn/score")
    async def churn(req: ChurnScoreRequest, p: Principal = Depends(principal)):
        return await arun("churn", svc.churn, req, p)

    @app.post("/v1/rewards/rank")
    async def rewards(req: RewardsRankRequest, p: Principal = Depends(principal)):
        return await arun("rewards", svc.rewards, req, p)

    @app.post("/v1/products/affinity")
    async def products(req: ProductsAffinityRequest, p: Principal = Depends(principal)):
        return await arun("products", svc.products, req, p)

    @app.post("/v1/menu/performance")
    async def menu_performance(req: MenuPerformanceRequest, p: Principal = Depends(principal)):
        return await arun("menu_performance", svc.menu_performance, req, p)

    @app.post("/v1/menu/forecast")
    async def menu_forecast(req: MenuForecastRequest, p: Principal = Depends(principal)):
        return await arun("menu_forecast", svc.menu_forecast, req, p)

    @app.post("/v1/campaigns/audience-score")
    async def audience(req: AudienceScoreRequest, p: Principal = Depends(principal)):
        return await arun("audience", svc.audience, req, p)

    @app.post("/v1/campaigns/uplift-estimate")
    async def uplift(req: UpliftEstimateRequest, p: Principal = Depends(principal)):
        return await arun("uplift", svc.uplift, req, p, timeout=timeout_s * 4)

    @app.post("/v1/insights/query")
    async def insights(req: InsightsQueryRequest, p: Principal = Depends(principal)):
        return await arun("insights", svc.insights, req, p, timeout=timeout_s * 4)

    # ------------------------------------------------------------ extensions: event ingestion and privacy
    @app.post("/v1/ingest/events")
    def ingest(req: IngestRequest, p: Principal = Depends(principal)):
        def _do(r):
            rep = ingestor.ingest(r.events, tenant_scope={r.tenant_id})
            metrics.inc("ingest_events_total", len(r.events), tenant=r.tenant_id)
            metrics.inc("ingest_rejected_total", len(rep.rejected), tenant=r.tenant_id)
            metrics.inc("ingest_duplicates_total", rep.duplicates, tenant=r.tenant_id)
            if rep.quarantined:
                metrics.inc("ingest_quarantined_batches_total", tenant=r.tenant_id)
            status = "validation_error" if rep.quarantined or (rep.accepted == 0 and rep.rejected) else "ok"
            cav = (["The whole batch was quarantined because too many events were invalid; nothing was committed."]
                   if rep.quarantined else ["Some events were rejected; see ingest_report.rejected."] if rep.rejected else [])
            return {"request_id": r.request_id, "tenant_id": r.tenant_id, "schema_version": r.schema_version,
                    "status": status, "ingest_report": rep.as_dict(), "results": [], "caveats": cav}
        return run("ingest", _do, req, p)

    @app.post("/v1/privacy/erase")
    def erase(req: PrivacyEraseRequest, p: Principal = Depends(principal)):
        def _do(r):
            out = ingestor.erase_customer(r.tenant_id, r.customer_id)
            metrics.inc("erasures_total", tenant=r.tenant_id)
            return {"request_id": r.request_id, "tenant_id": r.tenant_id, "schema_version": r.schema_version,
                    "status": "ok", "erased": out, "results": [],
                    "caveats": ["Deployed models trained before this erasure hold no per-customer records, but should be "
                                "retrained within the agreed unlearning window; see docs/security_and_privacy.md."]}
        return run("erase", _do, req, p, "privacy:erase")

    @app.get("/v1/ops/data-health/{tenant_id}")
    def data_health_ep(tenant_id: str, p: Principal = Depends(principal)):
        from src.monitoring.quality import data_health
        if "*" not in p.tenants:
            raise ApiError(403, "validation_error", "Data-health requires an operator credential.")
        return data_health(store, tenant_id, settings, now_fn())

    @app.get("/v1/ops/data-capabilities/{tenant_id}")
    def data_caps(tenant_id: str, p: Principal = Depends(principal)):
        from src.ingestion.quality import data_capabilities
        if not p.allows(tenant_id):
            metrics.inc("cross_tenant_denied_total")
            raise ApiError(403, "validation_error", "This service credential may not access the requested tenant.")
        return data_capabilities(store, settings, tenant_id, now_fn())

    # ------------------------------------------------------------ shared chatbot (spec section 19)
    @app.post("/v1/knowledge/ingest")
    def k_ingest(req: KnowledgeIngestRequest, p: Principal = Depends(principal)):
        def _do(r):
            with knowledge.write_lock:
                out = knowledge.ingest(r.document, p.tenants)
                persist_knowledge()
            return {"request_id": r.request_id, "tenant_id": r.tenant_id, "schema_version": r.schema_version, **out}
        return run("knowledge_ingest", _do, req, p, "knowledge:admin")

    @app.post("/v1/knowledge/reindex")
    def k_reindex(req: KnowledgeReindexRequest, p: Principal = Depends(principal)):
        def _do(r):
            with knowledge.write_lock:
                out = knowledge.reindex(r.document_id, r.version, r.metadata_patch, r.force, p.tenants)
                persist_knowledge()
            return {"request_id": r.request_id, "tenant_id": r.tenant_id, "schema_version": r.schema_version, **out}
        return run("knowledge_reindex", _do, req, p, "knowledge:admin")

    @app.post("/v1/knowledge/revoke")
    def k_revoke(req: KnowledgeRevokeRequest, p: Principal = Depends(principal)):
        def _do(r):
            with knowledge.write_lock:
                out = knowledge.revoke(r.document_id, r.version, r.reason, p.tenants)
                persist_knowledge()
            return {"request_id": r.request_id, "tenant_id": r.tenant_id, "schema_version": r.schema_version, **out}
        return run("knowledge_revoke", _do, req, p, "knowledge:admin")

    @app.post("/v1/chat/answer")
    async def chat_answer(req: ChatAnswerRequestBody, p: Principal = Depends(principal)):
        def _do(r):
            return knowledge.answer(r.request_id, r.tenant_id, r.session_id, r.claims_token, r.question, r.language)
        return await arun("chat", _do, req, p, "chat", timeout=timeout_s * 4)

    @app.get("/v1/chat/sources/{answer_id}")
    def chat_sources(answer_id: str, x_claims_token: str = Header(...), p: Principal = Depends(principal)):
        if not p.has_scope("chat"):
            raise ApiError(403, "validation_error", "This service credential lacks the 'chat' scope.")
        ctx = knowledge._context(x_claims_token)
        if not p.allows(ctx.tenant_id):
            metrics.inc("cross_tenant_denied_total")
            raise ApiError(403, "validation_error", "This service credential may not access the user's tenant.")
        limiter.check(ctx.tenant_id)
        return knowledge.sources(answer_id, x_claims_token)

    @app.post("/v1/chat/feedback")
    def chat_feedback(req: ChatFeedbackRequest, p: Principal = Depends(principal)):
        def _do(r):
            return {"request_id": r.request_id, **knowledge.feedback(r.answer_id, r.claims_token, r.rating, r.tenant_id)}
        return run("chat_feedback", _do, req, p, "chat")

    # ------------------------------------------------------------ ops (no tenant data)
    @app.get("/health")
    def health():
        return {"status": "ok", "service": "kharchify-ai-ml", "api_schema_version": API_SCHEMA_VERSION}

    @app.get("/ready")
    def ready():
        r = svc.readiness()
        chat = knowledge.readiness()
        chat_enabled = bool(settings.claims_secrets)
        r["chat"] = chat
        r["ready"] = r["ready"] and (chat["ready"] or not chat_enabled)
        r["model_availability"] = {t: {n: e.get("production") for n, e in ms.items()}
                                   for t, ms in registry.list_models().items()}
        return JSONResponse(status_code=200 if r["ready"] else 503, content=r)

    @app.get("/metrics", response_class=PlainTextResponse)
    def prom(p: Principal = Depends(principal)):
        if "*" not in p.tenants:
            raise ApiError(403, "validation_error", "Metrics require an operator credential.")
        return metrics.render_prometheus()

    return app
