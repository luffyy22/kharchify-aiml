"""Next-best reward ranking (spec 5.3). Baseline: segment rules + smoothed historical response + preference + fatigue.

The service ranks ONLY candidates supplied by the platform. It never creates, activates or applies rewards.
`response_score` is a relative ranking score, not a calibrated probability. `expected_incremental_lift` is returned
only when a valid (randomized) uplift estimate exists for the same reward type; otherwise it is null.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.ingestion.store import EventStore

from .filters import RewardCandidate, filter_candidates

MODEL_VERSION = "rewards_rules_1.0.0"
OBJECTIVES = ("retention", "revenue", "margin")


@dataclass
class RankedReward:
    reward_id: str
    rank: int
    response_score: float
    rank_score: float
    expected_incremental_lift: Optional[float]
    reason_codes: list[str]
    constraints_considered: list[str]


@dataclass
class RewardRanking:
    customer_id: str
    status: str
    ranked: list[RankedReward]
    excluded: list[dict]
    confidence: str
    model_version: str = MODEL_VERSION
    caveats: list[str] = field(default_factory=list)


class RewardHistory:
    """Smoothed historical redemption rate by (segment, reward_type) and per-customer exposure history."""

    def __init__(self, store: EventStore, settings: Settings, tenant_id: str, as_of: datetime,
                 segments: dict[str, str]) -> None:
        self.cfg = settings.rewards
        self.rate: dict[tuple[str, str], tuple[int, int]] = {}
        self.cust_exposed: dict[tuple[str, str], int] = {}
        self.cust_redeemed: dict[tuple[str, str], int] = {}
        rewards = store.rewards(tenant_id)
        camp = store.campaign_df(tenant_id, as_of)
        if camp.empty:
            return
        rtype = {rid: r.reward_type for rid, r in rewards.items()}
        camp = camp.dropna(subset=["offer_id"]).copy()
        camp["rtype"] = camp["offer_id"].map(rtype)
        camp = camp.dropna(subset=["rtype"])
        exposed = camp[camp["event_type"].isin(["sent", "delivered"])].drop_duplicates(["campaign_id", "customer_id"])
        redeemed = camp[camp["event_type"] == "redeemed"].drop_duplicates(["campaign_id", "customer_id"])
        for (cid, rt), n in exposed.groupby(["customer_id", "rtype"]).size().items():
            self.cust_exposed[(cid, rt)] = int(n)
        for (cid, rt), n in redeemed.groupby(["customer_id", "rtype"]).size().items():
            self.cust_redeemed[(cid, rt)] = int(n)
        for (cid, rt), n in self.cust_exposed.items():
            seg = segments.get(cid, "Unknown")
            e, r = self.rate.get((seg, rt), (0, 0))
            self.rate[(seg, rt)] = (e + n, r + self.cust_redeemed.get((cid, rt), 0))

    def segment_rate(self, segment: str) -> tuple[float, int]:
        """Smoothed redemption rate for a segment across all reward types."""
        e = sum(v[0] for (s, _), v in self.rate.items() if s == segment)
        r = sum(v[1] for (s, _), v in self.rate.items() if s == segment)
        k, p0 = self.cfg.smoothing_k, self.cfg.prior_rate
        return (r + p0 * k) / (e + k), e

    def response_rate(self, segment: str, rtype: str) -> tuple[float, int]:
        e, r = self.rate.get((segment, rtype), (0, 0))
        k, p0 = self.cfg.smoothing_k, self.cfg.prior_rate
        return (r + p0 * k) / (e + k), e


def rank_rewards(customer_id: str, outlet_id: str, candidates: list[RewardCandidate], as_of: datetime,
                 settings: Settings, segment_label: str | None, features_row: pd.Series | None,
                 cat_pref: dict[str, float] | None, history: RewardHistory | None, objective: str = "retention",
                 top_n: int = 5, uplift_by_type: dict[str, float] | None = None,
                 customer_budget: float | None = None) -> RewardRanking:
    cfg = settings.rewards
    cav = ["response_score ranks candidates; it is not a calibrated probability and not incremental uplift.",
           "The platform must re-validate eligibility, budget, consent and balance at execution time."]
    if features_row is None or features_row["n_orders_total"] < 1 or segment_label in (None, "Unknown"):
        return RewardRanking(customer_id, "insufficient_data", [], [], "low",
                             caveats=["No order history for this customer; no ranking was manufactured."])
    kept, dropped = filter_candidates(candidates, outlet_id, as_of, customer_budget)
    if not kept:
        return RewardRanking(customer_id, "ok", [], dropped, "low",
                             caveats=cav + ["No candidate passed the supplied eligibility constraints."])
    max_cost = max(max((c.cost_estimate for c in kept), default=0.0), 1e-9)
    w_cost = cfg.objective_cost_weight.get(objective, 0.25)
    seg_prior = cfg.segment_reward_prior.get(segment_label, {})
    scored = []
    for c in kept:
        reasons, cons = [], ["active", "outlet_scope", "active_dates", "budget"]
        prior = seg_prior.get(c.reward_type, 0.5)
        if c.reward_type in seg_prior:
            reasons.append("SEGMENT_FIT")
        rate, n_exp = history.response_rate(segment_label, c.reward_type) if history else (cfg.prior_rate, 0)
        rate_s = min(rate / cfg.rate_scale_cap, 1.0)
        if n_exp >= 30 and rate > cfg.prior_rate:
            reasons.append("HISTORICAL_RESPONSE_RATE")
        pref = 0.0
        if cat_pref and (c.eligible_category_ids or c.eligible_item_ids):
            mx = max(cat_pref.values()) if cat_pref else 0
            pref = max((cat_pref.get(k, 0.0) / mx for k in c.eligible_category_ids), default=0.0) if mx > 0 else 0.0
            if pref > 0.4:
                reasons.append("CATEGORY_PREFERENCE_MATCH")
        exposed = history.cust_exposed.get((customer_id, c.reward_type), 0) if history else 0
        redeemed = history.cust_redeemed.get((customer_id, c.reward_type), 0) if history else 0
        fatigue = 0.0
        if exposed >= cfg.fatigue_exposures and redeemed == 0:
            fatigue = 1.0
            reasons.append("OFFER_FATIGUE")
        if redeemed > 0:
            reasons.append("PRIOR_REDEMPTION")
        response = float(np.clip(0.40 * prior + 0.30 * rate_s + 0.15 * pref + 0.15 * (1 - fatigue) + 0.10 * min(redeemed, 1), 0, 1))
        cost_pen = w_cost * (c.cost_estimate / max_cost)
        if len(kept) > 1:
            reasons.append("COST_EFFICIENT" if c.cost_estimate <= 0.5 * max_cost else "HIGH_INCENTIVE_COST")
        lift = (uplift_by_type or {}).get(c.reward_type)
        scored.append((c, response, response - cost_pen, [r for r in reasons if r], cons, lift))
    scored.sort(key=lambda x: (-x[2], x[0].reward_id))
    ranked = [RankedReward(c.reward_id, i + 1, round(resp, 4), round(rs, 4), lift, rs_reasons, cons)
              for i, (c, resp, rs, rs_reasons, cons, lift) in enumerate(scored[:top_n])]
    n = float(features_row["n_orders_total"])
    conf = "low" if n < 3 else "medium" if n < 8 else "high"
    if not history or not history.rate:
        conf = "low" if conf == "high" else conf
        cav.append("No historical campaign outcomes available; ranking uses segment rules and preferences only.")
    return RewardRanking(customer_id, "ok", ranked, dropped, conf, caveats=cav)
