"""Orchestration between API requests, features, models and rankers. No HTTP concerns here."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.common.types import REASON_TEXT, Status
from src.features.store import FeatureService
from src.ingestion.pipeline import Ingestor
from src.ingestion.store import EventStore
from src.llm.assistant import InsightsAssistant
from src.models.affinity import AffinityModel
from src.models.campaign import VALID, estimate_uplift, uplift_by_reward_type
from src.models.churn import score_churn
from src.models.menu_insights import forecast_demand, item_performance, load_menu_data, weekday_pattern
from src.models.registry import ModelRegistry
from src.models.segmentation import segment_customers, unknown_result
from src.monitoring.drift import drift_report, freshness_report
from src.monitoring.metrics import Metrics
from src.api.auth import ApiError
from src.ranking.rewards import RewardHistory, rank_rewards

BAND_VALUE = {"low": 0.15, "medium": 0.45, "high": 0.75}


def _reasons(codes: list[str]) -> list[dict]:
    return [{"code": c, "text": REASON_TEXT.get(c, c)} for c in codes]


class IntelligenceService:
    def __init__(self, settings: Settings, store: EventStore, registry: ModelRegistry, metrics: Metrics,
                 ingestor: Ingestor, now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.settings, self.store, self.registry, self.metrics, self.ingestor = settings, store, registry, metrics, ingestor
        self.now_fn = now_fn
        self.features = FeatureService(store, settings)
        self.assistant = InsightsAssistant(settings, store, self.features, metrics, now_fn)
        self._aff: dict[tuple, AffinityModel] = {}
        self._hist: dict[tuple, RewardHistory] = {}
        self._uplift_types: dict[tuple, dict] = {}

    def _serving(self, tenant_id: str, name: str, routing_key: str | None = None):
        """Registry serving with optional environment pin (e.g. MODEL_CHURN_VERSION)."""
        pin = self.settings.model_pins.get(name.split("_")[0])
        if pin:
            versions = self.registry.list_models(tenant_id).get(tenant_id, {}).get(name, {}).get("versions", {})
            if pin in versions:
                return self.registry.load(tenant_id, name, pin), pin
        return self.registry.serving(tenant_id, name, routing_key)

    # ------------------------------------------------------------------ shared
    def _ctx(self, tenant_id: str, outlet_id: str | None, as_of: datetime | None):
        now = self.now_fn()
        as_of = as_of or now
        if as_of > now + timedelta(hours=1):
            raise ApiError(422, Status.validation_error.value, "as_of must not be in the future.")
        if outlet_id and self.store.has_tenant(tenant_id) and self.store.outlets(tenant_id) \
                and outlet_id not in self.store.outlets(tenant_id):
            raise ApiError(422, Status.validation_error.value, "Unknown outlet_id for this tenant.")
        snap = self.features.snapshot(tenant_id, as_of, outlet_id)
        stale = self.features.is_stale(snap)
        return as_of, snap, stale

    def _envelope(self, req, status: str, snap=None, results=None, next_cursor=None, caveats=None, **extra) -> dict:
        d = {"request_id": req.request_id, "tenant_id": req.tenant_id, "schema_version": req.schema_version,
             "status": status, "scored_at": self.now_fn().isoformat(),
             "feature_as_of": snap.as_of.isoformat() if snap else None,
             "data_freshness": snap.data_freshness.isoformat() if snap and snap.data_freshness else None,
             "results": results or [], "next_cursor": next_cursor, "caveats": caveats or []}
        d.update(extra)
        return d

    def _page(self, req) -> tuple[list[str], int, Optional[str]]:
        cfg = self.settings.api
        ids = list(dict.fromkeys(req.customer_ids))
        if len(ids) > cfg.max_batch_size:
            raise ApiError(422, Status.validation_error.value, f"customer_ids exceeds the batch limit of {cfg.max_batch_size}.")
        size = min(req.page_size or cfg.max_page_size, cfg.max_page_size)
        try:
            start = int(req.cursor) if req.cursor else 0
        except ValueError as e:
            raise ApiError(422, Status.validation_error.value, "Invalid cursor.") from e
        if start < 0 or start > len(ids):
            raise ApiError(422, Status.validation_error.value, "Cursor out of range.")
        end = start + size
        return ids[start:end], size, (str(end) if end < len(ids) else None)

    @staticmethod
    def _no_data(snap) -> bool:
        return snap.frame.empty

    # ------------------------------------------------------------------ segments
    def segments(self, req) -> dict:
        page, _, nxt = self._page(req)
        as_of, snap, stale = self._ctx(req.tenant_id, req.outlet_id, req.as_of)
        if self._no_data(snap):
            return self._envelope(req, Status.insufficient_data.value, snap, caveats=["No order history for this scope."],
                                  results=[{"customer_id": c, "status": Status.insufficient_data.value} for c in page],
                                  next_cursor=nxt)
        if stale:
            return self._stale(req, snap, page, nxt)
        segs = segment_customers(snap.frame, self.settings.segments, as_of)
        results = []
        for cid in page:
            r = segs.get(cid) or unknown_result(cid, as_of)
            results.append({"customer_id": cid,
                            "status": Status.ok.value if cid in segs else Status.insufficient_data.value,
                            "prediction": {"segment_id": r.segment_id, "segment_label": r.segment_label,
                                           "lifecycle_stage": r.lifecycle_stage, "rfm": r.rfm,
                                           "reason_codes": r.reason_codes, "reasons": _reasons(r.reason_codes),
                                           "quality_flag": r.quality_flag, "confidence": r.confidence, "effective_at": r.effective_at.isoformat(),
                                           "feature_window": r.feature_window, "model_version": r.model_version}})
        return self._envelope(req, Status.ok.value, snap, results, nxt)

    def _stale(self, req, snap, page, nxt) -> dict:
        return self._envelope(req, Status.stale_features.value, snap, [
            {"customer_id": c, "status": Status.stale_features.value} for c in page], nxt,
            ["Source data is older than the freshness limit; no scores were produced from stale features."])

    # ------------------------------------------------------------------ churn
    def churn(self, req) -> dict:
        cfg = self.settings.churn
        horizon = req.horizon_days or cfg.default_horizon_days
        if horizon not in cfg.supported_horizons:
            raise ApiError(400, Status.unsupported_request.value,
                           f"horizon_days must be one of {cfg.supported_horizons}.")
        page, _, nxt = self._page(req)
        as_of, snap, stale = self._ctx(req.tenant_id, req.outlet_id, req.as_of)
        if self._no_data(snap):
            return self._envelope(req, Status.insufficient_data.value, snap, caveats=["No order history for this scope."],
                                  results=[{"customer_id": c, "status": Status.insufficient_data.value} for c in page],
                                  next_cursor=nxt)
        if stale:
            return self._stale(req, snap, page, nxt)
        name = f"churn_h{horizon}"
        groups: dict[Optional[str], list[str]] = defaultdict(list)
        models: dict[Optional[str], object] = {}
        for cid in page:
            m, v = self._serving(req.tenant_id, name, cid)
            groups[v].append(cid)
            models[v] = m
        out: dict[str, dict] = {}
        for v, ids in groups.items():
            for r in score_churn(snap.frame, ids, horizon, models[v], cfg):
                out[r.customer_id] = {
                    "customer_id": r.customer_id, "status": r.status,
                    "prediction": None if r.status != "ok" and r.risk_band is None and r.risk_probability is None else {
                        "risk_probability": r.risk_probability, "risk_band": r.risk_band, "horizon_days": r.horizon_days,
                        "reason_codes": r.reason_codes, "reasons": _reasons(r.reason_codes), "confidence": r.confidence,
                        "calibrated": r.calibrated, "model_version": r.model_version, "note": r.note,
                        "data_freshness": snap.data_freshness.isoformat() if snap.data_freshness else None,
                        "scored_at": self.now_fn().isoformat(), "feature_as_of": snap.as_of.isoformat()}}
                if r.status != "ok":
                    out[r.customer_id]["note"] = r.note
        results = [out[c] for c in page]
        status = Status.ok.value if any(r["status"] == "ok" for r in results) else Status.insufficient_data.value
        extra = {}
        if all(v is None for v in groups):
            extra["caveats"] = ["No trained churn model is active for this tenant/horizon; rule baseline bands returned."]
        # lightweight drift monitor on served features
        for v in groups:
            m = models.get(v)
            if m is not None and getattr(m, "reference_stats", None):
                d = drift_report(m.reference_stats, snap.frame, self.settings)
                self.metrics.gauge("feature_drift_alerts", len(d["alerts"]), tenant=req.tenant_id, model=name)
        return self._envelope(req, status, snap, results, nxt, extra.get("caveats"))

    # ------------------------------------------------------------------ rewards
    def _affinity(self, tenant_id: str, as_of: datetime) -> AffinityModel:
        key = (tenant_id, self.store.version(tenant_id), self.features._bucket(as_of))
        if key not in self._aff:
            self._aff = {k: v for k, v in self._aff.items() if k[0] != tenant_id or k[1] == key[1]}
            self._aff[key] = AffinityModel.fit(self.store, self.settings, tenant_id, as_of)
        return self._aff[key]

    def _history(self, tenant_id: str, as_of: datetime, snap) -> RewardHistory:
        key = (tenant_id, self.store.version(tenant_id), self.features._bucket(as_of))
        if key not in self._hist:
            self._hist = {k: v for k, v in self._hist.items() if k[0] != tenant_id or k[1] == key[1]}
            segs = segment_customers(snap.frame, self.settings.segments, as_of)
            self._hist[key] = RewardHistory(self.store, self.settings, tenant_id, as_of,
                                            {c: r.segment_label for c, r in segs.items()})
        return self._hist[key]

    def _uplift_map(self, tenant_id: str, as_of: datetime) -> dict:
        key = (tenant_id, self.store.version(tenant_id))
        if key not in self._uplift_types:
            self._uplift_types = {k: v for k, v in self._uplift_types.items() if k[0] != tenant_id or k[1] == key[1]}
            self._uplift_types[key] = uplift_by_reward_type(self.store, self.settings, tenant_id, self.now_fn())
        return self._uplift_types[key]

    def rewards(self, req) -> dict:
        as_of, snap, stale = self._ctx(req.tenant_id, None, req.as_of)
        if stale and not self._no_data(snap):
            return self._envelope(req, Status.stale_features.value, snap,
                                  caveats=["Source data is stale; no ranking produced."])
        seg = segment_customers(snap.frame, self.settings.segments, as_of).get(req.customer_id)
        row = snap.frame.loc[req.customer_id] if req.customer_id in snap.frame.index else None
        aff = self._affinity(req.tenant_id, as_of)
        hist = self._history(req.tenant_id, as_of, snap)
        rk = rank_rewards(req.customer_id, req.outlet_id, req.candidates, as_of, self.settings,
                          seg.segment_label if seg else None, row, aff.cust_cat_w.get(req.customer_id), hist,
                          req.objective, req.top_n, self._uplift_map(req.tenant_id, as_of), req.customer_budget)
        result = {"customer_id": rk.customer_id, "status": rk.status, "segment_label": seg.segment_label if seg else "Unknown",
                  "ranked_rewards": [r.__dict__ for r in rk.ranked], "excluded": rk.excluded,
                  "confidence": rk.confidence, "model_version": rk.model_version, "objective": req.objective}
        return self._envelope(req, rk.status, snap, [result], caveats=rk.caveats)

    # ------------------------------------------------------------------ products
    def products(self, req) -> dict:
        as_of, snap, stale = self._ctx(req.tenant_id, None, req.as_of)
        has_items = self.store.has_item_sales(req.tenant_id)
        if not self.store.has_tenant(req.tenant_id) or (self._no_data(snap) and not has_items):
            return self._envelope(req, Status.insufficient_data.value, snap, caveats=["No order or item-sales history."])
        if stale:
            return self._envelope(req, Status.stale_features.value, snap, caveats=["Source data is stale."])
        r = self._affinity(req.tenant_id, as_of).recommend(req.customer_id, req.outlet_id, req.candidate_item_ids,
                                                           req.top_n, req.daypart)
        res = {"customer_id": r.customer_id, "status": r.status, "confidence": r.confidence, "note": r.note,
               "items": [{**i.__dict__, "reasons": _reasons(i.reason_codes)} for i in r.items], "categories": r.categories,
               "model_version": "affinity_stats_1.0.0",
               "popularity_source": self._affinity(req.tenant_id, as_of).popularity_source}
        caveats = ["Availability is advisory; the platform must re-check stock and dietary rules."]
        if self._no_data(snap):
            caveats.append("Only item-level sales are available (no customer-level orders): results are outlet popularity, not personalised.")
        return self._envelope(req, r.status if r.status != "ok" else Status.ok.value, snap, [res], caveats=caveats)

    # ------------------------------------------------------------------ campaigns
    def audience(self, req) -> dict:
        page, _, nxt = self._page(req)
        as_of, snap, stale = self._ctx(req.tenant_id, req.outlet_id, req.as_of)
        if self._no_data(snap):
            return self._envelope(req, Status.insufficient_data.value, snap, caveats=["No order history."], next_cursor=nxt,
                                  results=[{"customer_id": c, "status": Status.insufficient_data.value} for c in page])
        if stale:
            return self._stale(req, snap, page, nxt)
        oc = req.offer_context
        segs = segment_customers(snap.frame, self.settings.segments, as_of)
        seg_map = {c: r.segment_label for c, r in segs.items()}
        hist = self._history(req.tenant_id, as_of, snap)
        rtype = oc.reward_type
        if not rtype and oc.offer_id:
            rw = self.store.rewards(req.tenant_id).get(oc.offer_id)
            rtype = rw.reward_type if rw else None
        resp_model, resp_v = self.registry.serving(req.tenant_id, "response_propensity")
        upl_model, upl_v = self.registry.serving(req.tenant_id, "uplift_tlearner")
        if upl_model is not None and not upl_model.valid:
            upl_model = None
        h = self.settings.churn.default_horizon_days
        churn_model, _ = self.registry.serving(req.tenant_id, f"churn_h{h}")
        caveats = ["Scores rank likelihood to respond; they do not prove an offer causes a visit."]
        results, excluded = [], defaultdict(int)
        scorable = []
        for cid in page:
            if oc.channel:
                cs = self.store.consent_status(req.tenant_id, cid, "marketing", oc.channel, as_of)
                if cs != "granted":
                    reason = "CONSENT_WITHDRAWN" if cs == "withdrawn" else "NO_CONSENT_RECORD"
                    excluded[reason] += 1
                    results.append({"customer_id": cid, "status": "excluded", "excluded_reason": reason})
                    continue
            if cid not in snap.frame.index or snap.frame.loc[cid, "n_orders_total"] < 1:
                results.append({"customer_id": cid, "status": Status.insufficient_data.value,
                                "note": "No order history; no score manufactured."})
                continue
            scorable.append(cid)
        scored: dict[str, dict] = {}
        if scorable:
            fr = snap.frame.loc[scorable]
            if resp_model is not None:
                base = dict(zip(scorable, resp_model.predict(fr)))
                basis = "response_propensity_model"
                if not resp_model.trained_on_randomized_only:
                    caveats.append("Propensity model was trained on non-randomized targeting; selection bias possible.")
            else:
                base = {}
                for c in scorable:
                    base[c] = (hist.response_rate(seg_map.get(c, "Unknown"), rtype)[0] if rtype
                               else hist.segment_rate(seg_map.get(c, "Unknown"))[0])
                basis = "cohort_response_baseline"
                caveats.append("No trained response model; scores come from smoothed historical response rates by segment.")
            churn_val = {}
            if churn_model is not None:
                churn_val = dict(zip(scorable, churn_model.predict_proba(fr)))
            upl = dict(zip(scorable, upl_model.score(fr))) if upl_model is not None else {}
            aov = fr["average_order_value"].fillna(fr["average_order_value"].median())
            aov_n = (aov / max(float(aov.median()), 1e-9)).clip(0.25, 2.0) / 2.0
            for c in scorable:
                b = float(base[c]) / self.settings.rewards.rate_scale_cap
                b = min(b, 1.0)
                cr = churn_val.get(c)
                if req.campaign_objective in ("retention", "reactivation") and cr is not None:
                    s = 0.5 * b + 0.5 * float(cr)
                elif req.campaign_objective == "revenue":
                    s = b * float(aov_n[c]) * 2
                else:
                    s = b
                entry = {"score": s, "response_estimate": round(float(base[c]), 4), "score_basis": basis,
                         "churn_risk": round(float(cr), 4) if cr is not None else None}
                if c in upl:
                    entry["uplift_band"] = upl_model.band(float(upl[c]))
                    entry["uplift_score"] = round(float(upl[c]), 4)
                scored[c] = entry
            if upl_model is not None:
                order = pd.Series({c: scored[c]["uplift_score"] for c in scored}).rank(pct=True)
                for c in scored:
                    scored[c]["score"], scored[c]["score_basis"] = float(order[c]), "uplift_model"
            else:
                caveats.append("No valid randomized uplift model: persuadable customers cannot be identified.")
        sc = pd.Series({c: v["score"] for c, v in scored.items()})
        bands = {}
        if len(sc) >= 4:
            q = sc.quantile([0.5, 0.8])
            bands = {c: ("high" if s >= q.iloc[1] else "medium" if s >= q.iloc[0] else "low") for c, s in sc.items()}
        final = []
        for r in results:
            final.append(r)
        for c, e in scored.items():
            seg_label = seg_map.get(c, "Unknown")
            final.append({"customer_id": c, "status": Status.ok.value, "score": round(float(e.pop("score")), 4),
                          "score_band": bands.get(c, "unbanded"), "segment_label": seg_label, **e})
        order_idx = {c: i for i, c in enumerate(page)}
        final.sort(key=lambda r: order_idx[r["customer_id"]])
        summary = {"scored": len(scored), "excluded_by_reason": dict(excluded),
                   "segment_counts": pd.Series([seg_map.get(c, "Unknown") for c in scored]).value_counts().to_dict(),
                   "score_band_counts": pd.Series(list(bands.values())).value_counts().to_dict() if bands else {}}
        status = Status.ok.value if scored else Status.insufficient_data.value
        return self._envelope(req, status, snap, final, nxt, sorted(set(caveats)), audience_summary=summary,
                              model_versions={"response": resp_v, "uplift": upl_v if upl_model else None})

    def uplift(self, req) -> dict:
        now = self.now_fn()
        est = estimate_uplift(self.store, self.settings, req.tenant_id, req.campaign_id, req.as_of or now,
                              req.outcome_window_days, req.treatment_arm, req.control_arm, req.margin_rate,
                              req.offer_cost_per_redemption, req.expected_treatment_share)
        status = Status.ok.value if est.validity_status in VALID else Status.insufficient_data.value
        return {"request_id": req.request_id, "tenant_id": req.tenant_id, "schema_version": req.schema_version,
                "status": status, "scored_at": now.isoformat(), "campaign_id": req.campaign_id,
                "validity_status": est.validity_status, "uplift_estimate": est.uplift_estimate, "interval": est.interval,
                "sample_size": est.sample_size, "funnel": est.funnel, "descriptive_only": est.descriptive or None,
                "outcome_window_days": est.outcome_window_days, "caveats": est.caveats, "results": [],
                "next_cursor": None, "feature_as_of": None,
                "data_freshness": (self.store.data_freshness(req.tenant_id).isoformat()
                                   if self.store.data_freshness(req.tenant_id) else None)}

    # ------------------------------------------------------------------ item-level analytics
    def _menu_ctx(self, req, window_days=None):
        now = self.now_fn()
        as_of = req.as_of or now
        if as_of > now + timedelta(hours=1):
            raise ApiError(422, Status.validation_error.value, "as_of must not be in the future.")
        known = self.store.outlets(req.tenant_id)
        if req.outlet_id and known and req.outlet_id not in known:
            raise ApiError(422, Status.validation_error.value, "Unknown outlet_id for this tenant.")
        md = load_menu_data(self.store, req.tenant_id, as_of, req.outlet_id, window_days)
        fresh = md.full["occurred_at"].max().to_pydatetime() if not md.full.empty else None
        stale = fresh is None or (as_of - fresh) > timedelta(hours=self.settings.features.max_data_staleness_hours)
        return as_of, md, fresh, stale

    def _menu_envelope(self, req, status, as_of, fresh, results, caveats):
        d = self._envelope(req, status, None, results, None, caveats)
        d["feature_as_of"] = as_of.isoformat()
        d["data_freshness"] = fresh.isoformat() if fresh else None
        return d

    def menu_performance(self, req) -> dict:
        as_of, md, fresh, stale = self._menu_ctx(req, req.window_days or self.settings.menu.window_days_default)
        perf = item_performance(md, self.settings.menu, req.top_n, req.category_id)
        if perf["status"] != "ok":
            return self._menu_envelope(req, Status.insufficient_data.value, as_of, fresh, [], perf.get("caveats", []))
        perf["weekday_pattern"] = weekday_pattern(md, self.settings.menu)
        caveats = list(perf.pop("caveats"))
        if stale:
            caveats.append(f"The latest sales data is from {perf['period']['end']}, older than the freshness limit; this describes that "
                           "past period, not today.")
        return self._menu_envelope(req, Status.ok.value, as_of, fresh, [perf], caveats)

    def menu_forecast(self, req) -> dict:
        as_of, md, fresh, stale = self._menu_ctx(req)
        if md.full.empty:
            return self._menu_envelope(req, Status.insufficient_data.value, as_of, fresh, [], ["No item-level sales are available."])
        if stale:
            return self._menu_envelope(req, Status.stale_features.value, as_of, fresh, [],
                                       ["The latest sales data is older than the freshness limit, so no forward-looking forecast "
                                        "was produced. Send recent data (or pass an earlier as_of for a historical backtest)."])
        f = forecast_demand(md, self.settings.menu, req.horizon_days, req.level, req.target_id)
        st = f["status"]
        status = {"ok": Status.ok.value, "insufficient_data": Status.insufficient_data.value,
                  "unsupported_request": Status.unsupported_request.value}[st]
        return self._menu_envelope(req, status, as_of, fresh, [f] if st == "ok" else [], f.get("caveats", []) if st != "ok" else f.pop("caveats"))

    # ------------------------------------------------------------------ insights
    def insights(self, req) -> dict:
        a = self.assistant.answer(req.tenant_id, req.user_role, req.outlet_scope, req.question,
                                  req.date_range.start, req.date_range.end)
        self.metrics.inc("insights_requests_total", status=a.status)
        return {"request_id": req.request_id, "tenant_id": req.tenant_id, "schema_version": req.schema_version,
                "status": a.status, "scored_at": self.now_fn().isoformat(), "answer": a.answer,
                "metric_sources": a.metric_sources, "definitions": a.definitions, "period": a.period,
                "outlet_scope": a.outlet_scope, "comparison_baseline": a.comparison_baseline,
                "sample_size": a.sample_size, "caveats": a.caveats, "refusal_code": a.refusal_code,
                "results": [], "next_cursor": None, "feature_as_of": None, "data_freshness": None}

    # ------------------------------------------------------------------ ops
    def readiness(self) -> dict:
        checks = {"store": True, "config_loaded": True, "artifact_registry": self.registry.manifest_path.exists()}
        return {"ready": all(checks.values()), "checks": checks, "tenants_loaded": len(self.store.tenants()),
                "config_hash": self.settings.config_hash()}
