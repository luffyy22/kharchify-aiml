"""Business KPIs (spec section 15), computed from source-of-truth events, not from model logs."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.features.compute import build_snapshot, visit_orders
from src.ingestion.store import EventStore, _to_utc
from src.models.campaign import VALID, assess_design, estimate_uplift, _outcomes
from src.models.segmentation import segment_customers


def _first_orders(store, settings, tenant_id, as_of):
    o = visit_orders(store, settings, tenant_id, as_of).sort_values("completed_at")
    return o, o.groupby("customer_id")["completed_at"].agg(["first"]).rename(columns={"first": "first_order"})


def repeat_purchase_rate(store: EventStore, settings: Settings, tenant_id: str, cohort_start: datetime,
                         cohort_end: datetime, window_days: int, as_of: datetime) -> dict:
    o, first = _first_orders(store, settings, tenant_id, as_of)
    if first.empty:
        return {"status": "insufficient_data"}
    cohort = first[(first["first_order"] >= _to_utc(cohort_start)) & (first["first_order"] <= _to_utc(cohort_end))]
    eligible = cohort[cohort["first_order"] + pd.Timedelta(days=window_days) <= _to_utc(as_of)]   # window fully observed
    if eligible.empty:
        return {"status": "insufficient_data", "note": "No cohort customer has a fully observed window yet."}
    m = o.merge(eligible, left_on="customer_id", right_index=True)
    again = m[(m["completed_at"] > m["first_order"]) & (m["completed_at"] <= m["first_order"] + pd.Timedelta(days=window_days))]
    return {"status": "ok", "cohort_customers": int(len(cohort)), "eligible_customers": int(len(eligible)),
            "repeat_customers": int(again["customer_id"].nunique()),
            "repeat_purchase_rate": round(again["customer_id"].nunique() / len(eligible), 4), "window_days": window_days}


def time_to_second_order(store: EventStore, settings: Settings, tenant_id: str, cohort_start: datetime,
                         cohort_end: datetime, as_of: datetime) -> dict:
    o, first = _first_orders(store, settings, tenant_id, as_of)
    cohort = first[(first["first_order"] >= _to_utc(cohort_start)) & (first["first_order"] <= _to_utc(cohort_end))]
    if cohort.empty:
        return {"status": "insufficient_data"}
    second = o.groupby("customer_id")["completed_at"].apply(lambda s: s.iloc[1] if len(s) > 1 else pd.NaT)
    d = (second.reindex(cohort.index) - cohort["first_order"]).dt.total_seconds() / 86400
    got = d.dropna()
    return {"status": "ok", "cohort_customers": int(len(cohort)), "with_second_order": int(len(got)),
            "median_days": round(float(got.median()), 2) if len(got) else None,
            "mean_days": round(float(got.mean()), 2) if len(got) else None,
            "note": "Right-censored: customers without a second order yet are excluded from the timing statistics."}


def at_risk_recovery_rate(store: EventStore, settings: Settings, tenant_id: str, campaign_id: str, as_of: datetime,
                          window_days: int = 14) -> dict:
    camp = store.campaign_df(tenant_id, as_of)
    status, _, asg, size = assess_design(camp, campaign_id, window_days, as_of, settings)
    c = camp[camp["campaign_id"] == campaign_id]
    a = c[c["event_type"] == "assigned"].sort_values("occurred_at").drop_duplicates("customer_id")
    if a.empty:
        return {"status": "insufficient_data"}
    t0 = a["occurred_at"].min().to_pydatetime()
    snap = build_snapshot(store, settings, tenant_id, t0)
    segs = segment_customers(snap.frame, settings.segments, t0)
    risk = {cid for cid, s in segs.items() if s.segment_label == "At Risk"}
    a = a[a["customer_id"].isin(risk)].assign(t0=lambda d: d["occurred_at"])[["customer_id", "arm", "t0"]]
    if a.empty:
        return {"status": "insufficient_data", "note": "No At Risk customers in this campaign."}
    out = _outcomes(store, settings, tenant_id, a, window_days, as_of)
    res = {"status": "ok", "at_risk_assigned": int(len(out)), "design_validity": status}
    for arm in ("treatment", "control"):
        s = out[out["arm"] == arm]
        res[f"{arm}_recovery_rate"] = round(float(s["conv"].mean()), 4) if len(s) else None
        res[f"{arm}_n"] = int(len(s))
    if res.get("control_n"):
        res["incremental_recovery"] = round(res["treatment_recovery_rate"] - res["control_recovery_rate"], 4)
    else:
        res["note"] = "No holdout: recovery cannot be attributed to the campaign."
    return res


def recommendation_acceptance(store: EventStore, tenant_id: str, kind: str | None = None) -> dict:
    r = store.recommendations_df(tenant_id)
    if r.empty:
        return {"status": "insufficient_data", "note": "The platform has not supplied recommendation impression/selection events."}
    if kind:
        r = r[r["kind"] == kind]
    shown = r[r["event_type"] == "shown"]["recommendation_id"].nunique()
    acc = r[r["event_type"].isin(["selected", "accepted"])]["recommendation_id"].nunique()
    return {"status": "ok" if shown else "insufficient_data", "shown": int(shown), "accepted_or_selected": int(acc),
            "acceptance_rate": round(acc / shown, 4) if shown else None}


def model_coverage(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime) -> dict:
    snap = build_snapshot(store, settings, tenant_id, as_of)
    f = snap.frame
    eligible = f[f["days_since_last_completed_order"] <= settings.features.active_lookback_days]
    if eligible.empty:
        return {"status": "insufficient_data"}
    scored = (eligible["n_orders_total"] >= settings.churn.min_orders_to_score).sum()
    return {"status": "ok", "eligible_customers": int(len(eligible)), "validly_scored": int(scored),
            "coverage": round(float(scored / len(eligible)), 4)}


def ai_service_cost(metrics_snapshot: dict, active_outlets: int, compute_cost_usd: float | None = None) -> dict:
    c = metrics_snapshot["counters"]
    scored = sum(v for k, v in c.items() if k.startswith("customers_scored_total"))
    llm = sum(v for k, v in c.items() if k.startswith("llm_cost_usd_total"))
    total = llm + (compute_cost_usd or 0.0)
    return {"customers_scored": scored, "llm_cost_usd": round(llm, 6), "compute_cost_usd": compute_cost_usd,
            "cost_per_1000_customers_usd": round(total / scored * 1000, 6) if scored else None,
            "cost_per_active_outlet_usd": round(total / active_outlets, 6) if active_outlets else None,
            "note": "compute_cost_usd must be supplied from infrastructure billing; it is not measurable inside the service."
            if compute_cost_usd is None else ""}


def kpi_report(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime, campaign_id: str | None = None) -> dict:
    cohort_end = as_of - timedelta(days=45)
    cohort_start = cohort_end - timedelta(days=60)
    rep = {"as_of": as_of.isoformat(),
           "repeat_purchase_rate_30d": repeat_purchase_rate(store, settings, tenant_id, cohort_start, cohort_end, 30, as_of),
           "time_to_second_order": time_to_second_order(store, settings, tenant_id, cohort_start, cohort_end, as_of),
           "recommendation_acceptance": recommendation_acceptance(store, tenant_id),
           "model_coverage": model_coverage(store, settings, tenant_id, as_of)}
    if campaign_id:
        est = estimate_uplift(store, settings, tenant_id, campaign_id, as_of)
        rep["incremental_conversion_lift"] = est.uplift_estimate["incremental_conversion"] if est.uplift_estimate else {
            "status": "not_measurable", "validity": est.validity_status}
        rep["incremental_contribution_margin"] = (est.uplift_estimate or {}).get("incremental_contribution_margin_per_customer") \
            or {"status": "not_measurable", "validity": est.validity_status}
        rep["at_risk_recovery"] = at_risk_recovery_rate(store, settings, tenant_id, campaign_id, as_of)
    return rep
