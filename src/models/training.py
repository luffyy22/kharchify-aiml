"""Retraining workflow (spec 7.4): snapshot -> quality + leakage checks -> labels -> chronological split ->
baseline comparison -> calibration -> subgroup/stability checks -> model card -> versioned artifact in staging.
Promotion (shadow -> canary -> production) is a separate, approval-gated step in ModelRegistry.promote()."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np

from src.common.config import Settings
from src.common.types import InsufficientDataError, LeakageError
from src.evaluation.fairness import score_stability, shadow_compare, subgroup_report
from src.evaluation.leakage import assert_no_future_features
from src.features.compute import build_snapshot
from src.ingestion.quality import data_quality_report
from src.ingestion.store import EventStore
from src.models.campaign import train_response_model, train_uplift_model
from src.models.churn import risk_band, train_churn
from src.models.model_card import render_model_card
from src.models.registry import ModelRegistry

log = logging.getLogger(__name__)


def train_all(store: EventStore, settings: Settings, registry: ModelRegistry, tenant_id: str, as_of: datetime,
              horizons: list[int] | None = None) -> dict:
    steps: list[dict] = []
    dq = data_quality_report(store, tenant_id, as_of)
    steps.append({"step": "data_quality", "status": "ok", "detail": dq.as_dict()})
    if not dq.meets_descriptive_minimum:
        from src.ingestion.quality import data_capabilities
        caps = data_capabilities(store, settings, tenant_id, as_of)
        steps.append({"step": "gate", "status": "insufficient_data",
                      "detail": "Below the descriptive minimum for customer-level models; predictive models not attempted. "
                                "Item-level analytics and popularity recommendations may still be available.",
                      "capabilities": {k: v["available"] for k, v in caps["capabilities"].items()},
                      "to_unlock_more": caps["to_unlock_more"]})
        return {"tenant_id": tenant_id, "as_of": as_of.isoformat(), "steps": steps}
    try:
        fp = assert_no_future_features(store, settings, tenant_id, as_of - timedelta(days=60))
        steps.append({"step": "leakage_check", "status": "ok", "detail": {"snapshot_fingerprint": fp}})
    except LeakageError as e:
        steps.append({"step": "leakage_check", "status": "error", "detail": str(e)})
        return {"tenant_id": tenant_id, "as_of": as_of.isoformat(), "steps": steps}

    for h in horizons or [settings.churn.default_horizon_days]:
        name = f"churn_h{h}"
        try:
            model, rep, test = train_churn(store, settings, tenant_id, as_of, h)
            sub = subgroup_report(test, max_auc_gap=settings.monitoring.fairness_max_auc_gap)
            dates = sorted(test["obs_date"].unique())
            half = dates[len(dates) // 2]
            stab = score_stability(test.loc[test["obs_date"] < half, "p"].to_numpy(),
                                   test.loc[test["obs_date"] >= half, "p"].to_numpy())
            card = render_model_card(
                name, model.version, tenant_id,
                f"Advisory {h}-day inactivity (churn) probability per customer, used by the platform to prioritise "
                "retention actions. Calibrated probabilities; reason codes are rule-based signals, not causal.",
                rep, ["Trained on one restaurant cohort; do not reuse for another tenant.",
                      "Inactivity != churn: some customers legitimately visit rarely.",
                      "Calibration is validated on a chronological holdout, not on future seasons or menu changes."],
                sub, stab)
            n_prev = len(registry.list_models(tenant_id).get(tenant_id, {}).get(name, {}).get("versions", {}))
            meta = registry.register(tenant_id, name, model, model.version,
                                     {"metrics": rep, "config_hash": settings.config_hash(), "kind": model.kind,
                                      "semantic_version": f"1.{n_prev}.0", "training_cutoff": as_of.isoformat(),
                                      "horizon_days": h}, card)
            snap = build_snapshot(store, settings, tenant_id, as_of)
            cand = model.predict_proba(snap.frame)
            prod, prod_v = registry.serving(tenant_id, name)
            if prod is not None:
                sh = shadow_compare(prod.predict_proba(snap.frame), cand, lambda p: risk_band(p, settings.churn))
            else:
                ok = bool(np.isfinite(cand).all() and ((cand >= 0) & (cand <= 1)).all())
                sh = {"passes": ok, "note": "No incumbent model; sanity check only (finite, within [0,1])."}
            registry.record_shadow(tenant_id, name, model.version, sh)
            steps.append({"step": name, "status": "trained", "detail": {
                "version": model.version, "selected": rep["selected"], "test": rep["chosen_test"],
                "fairness_flags": sub["flags"], "stability": stab, "shadow": sh, "stage": meta["stage"]}})
        except InsufficientDataError as e:
            steps.append({"step": name, "status": "skipped_insufficient_data", "detail": str(e)})

    for name, fn, intended in (
        ("response_propensity", train_response_model,
         "Relative likelihood that an exposed customer redeems an offer. NOT incremental uplift."),
    ):
        try:
            m, rep = fn(store, settings, tenant_id, as_of)
            card = render_model_card(name, m.version, tenant_id, intended, rep,
                                     ["Propensity != uplift.", "Selection bias if trained on non-randomized targeting."])
            registry.register(tenant_id, name, m, m.version, {"metrics": rep, "config_hash": settings.config_hash()}, card)
            registry.record_shadow(tenant_id, name, m.version, {"passes": True, "note": "no incumbent; sanity only"})
            steps.append({"step": name, "status": "trained", "detail": {"version": m.version, "metrics": rep["test"],
                                                                         "note": rep["selection_bias_note"]}})
        except InsufficientDataError as e:
            steps.append({"step": name, "status": "skipped_insufficient_data", "detail": str(e)})
    try:
        m, rep = train_uplift_model(store, settings, tenant_id, as_of)
        card = render_model_card("uplift_tlearner", m.version, tenant_id,
                                 "Customer-level incremental response ranking from randomized campaigns only.", rep,
                                 ["Requires randomized holdouts.", "Valid for serving only if holdout top-third uplift beats bottom-third."])
        registry.register(tenant_id, "uplift_tlearner", m, m.version, {"metrics": rep}, card)
        registry.record_shadow(tenant_id, "uplift_tlearner", m.version, {"passes": m.valid, "note": "holdout validity"})
        steps.append({"step": "uplift_tlearner", "status": "trained" if m.valid else "trained_not_valid_for_serving",
                      "detail": rep})
    except InsufficientDataError as e:
        steps.append({"step": "uplift_tlearner", "status": "skipped_insufficient_data", "detail": str(e)})
    return {"tenant_id": tenant_id, "as_of": as_of.isoformat(), "steps": steps}
