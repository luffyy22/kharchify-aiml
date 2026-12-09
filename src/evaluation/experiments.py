"""Online-experiment rules (spec 10.1): pre-registration, power, customer-level randomization, guardrails."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from src.ingestion.store import EventStore, _to_utc

REQUIRED_GUARDRAILS = {"contribution_margin", "discount_cost", "opt_out_rate", "complaint_rate", "customer_fatigue"}
PRIMARY_METRICS = {"incremental_conversion", "incremental_net_revenue", "incremental_contribution_margin"}


@dataclass
class ExperimentPlan:
    campaign_id: str
    primary_metric: str
    guardrail_metrics: list[str]
    observation_window_days: int
    minimum_detectable_effect: float       # absolute difference in the primary conversion rate
    baseline_rate: float
    alpha: float = 0.05
    power: float = 0.80
    treatment_share: float = 0.5
    randomization_unit: str = "customer"
    preregistered_at: Optional[datetime] = None
    notes: str = ""


def validate_plan(plan: ExperimentPlan) -> list[str]:
    p = []
    if plan.primary_metric not in PRIMARY_METRICS:
        p.append(f"primary_metric must be one of {sorted(PRIMARY_METRICS)}")
    missing = REQUIRED_GUARDRAILS - set(plan.guardrail_metrics)
    if missing:
        p.append(f"missing guardrail metrics: {sorted(missing)}")
    if plan.observation_window_days < 7:
        p.append("observation window must be at least 7 days")
    if not 0 < plan.minimum_detectable_effect < 1:
        p.append("minimum_detectable_effect must be in (0,1)")
    if not 0 < plan.baseline_rate < 1:
        p.append("baseline_rate must be in (0,1)")
    if plan.randomization_unit != "customer":
        p.append("randomize at customer level so nobody is in both arms")
    if not 0.05 <= plan.treatment_share <= 0.95:
        p.append("treatment_share must be between 5% and 95%")
    if plan.preregistered_at is None:
        p.append("plan must be pre-registered (preregistered_at) before the first send")
    return p


def required_sample_size_per_arm(baseline_rate: float, mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    p1, p2 = baseline_rate, min(baseline_rate + mde, 0.999)
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p1 + p2) / 2
    n = ((za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / (p2 - p1) ** 2
    return int(math.ceil(n))


def minimum_detectable_effect(n_per_arm: int, baseline_rate: float, alpha: float = 0.05, power: float = 0.8) -> float:
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return float((za + zb) * math.sqrt(2 * baseline_rate * (1 - baseline_rate) / max(n_per_arm, 1)))


def assign_arms(customer_ids: list[str], campaign_id: str, salt: str, treatment_share: float = 0.5,
                strata: dict[str, str] | None = None) -> dict[str, str]:
    """Deterministic customer-level randomization via hashing (reproducible, one arm per customer).
    With `strata`, assignment is balanced within each stratum by ranking hashes."""
    def h(c: str) -> float:
        return int(hashlib.sha256(f"{salt}|{campaign_id}|{c}".encode()).hexdigest()[:12], 16) / 16 ** 12
    out: dict[str, str] = {}
    groups: dict[str, list[str]] = {}
    for c in dict.fromkeys(customer_ids):
        groups.setdefault((strata or {}).get(c, "_all"), []).append(c)
    for _, ids in groups.items():
        ids.sort(key=h)
        n_t = int(round(len(ids) * treatment_share))
        for i, c in enumerate(ids):
            out[c] = "treatment" if i < n_t else "control"
    return out


def guardrail_report(store: EventStore, tenant_id: str, campaign_id: str, as_of: datetime, window_days: int,
                     offer_cost_per_redemption: float = 0.0) -> dict:
    """Guardrails per arm: opt-outs, low ratings (complaint proxy), discount cost share. Margin comes from uplift."""
    camp = store.campaign_df(tenant_id, as_of)
    c = camp[camp["campaign_id"] == campaign_id]
    asg = c[c["event_type"] == "assigned"].sort_values("occurred_at").drop_duplicates("customer_id")
    if asg.empty:
        return {"status": "no_assignment_events"}
    td = store._tenants[tenant_id]
    t0 = asg.set_index("customer_id")["occurred_at"]
    arm = asg.set_index("customer_id")["arm"].fillna("none")
    optout = {cid: False for cid in asg["customer_id"]}
    for (cid, purpose), evs in td.consent.items():
        if cid in optout and purpose == "marketing":
            for e in evs:
                if e.status.value == "withdrawn" and t0[cid] < _to_utc(e.occurred_at) <= t0[cid] + pd.Timedelta(days=window_days):
                    optout[cid] = True
    low = {cid: False for cid in asg["customer_id"]}
    for f in td.feedback:
        if f.customer_id in low and f.rating <= 2 and t0[f.customer_id] < _to_utc(f.occurred_at) <= t0[f.customer_id] + pd.Timedelta(days=window_days):
            low[f.customer_id] = True
    redeemed = set(c[c["event_type"] == "redeemed"]["customer_id"])
    out = {}
    for a in sorted(set(arm)):
        ids = arm[arm == a].index
        out[a] = {"customers": int(len(ids)), "opt_out_rate": round(float(np.mean([optout[i] for i in ids])), 4),
                  "low_rating_rate": round(float(np.mean([low[i] for i in ids])), 4),
                  "redemptions": int(sum(i in redeemed for i in ids)),
                  "discount_cost": round(float(sum(i in redeemed for i in ids) * offer_cost_per_redemption), 2)}
    t, k = out.get("treatment"), out.get("control")
    flags = []
    if t and k and t["customers"] >= 100 and k["customers"] >= 100:
        if t["opt_out_rate"] - k["opt_out_rate"] > 0.01:
            flags.append("opt-out rate is more than 1 point higher in treatment")
        if t["low_rating_rate"] - k["low_rating_rate"] > 0.02:
            flags.append("low-rating (complaint proxy) rate is higher in treatment")
    return {"status": "ok", "by_arm": out, "flags": flags,
            "note": "No explicit complaint or fatigue events exist in the v1.0 contract: low ratings are a proxy; ask the "
                    "platform to supply complaint events and per-customer send counts for full guardrail coverage."}
