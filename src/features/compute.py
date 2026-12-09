"""Point-in-time customer feature snapshots (spec 5.1 / 5.2 feature lists).

Only data with occurred_at <= as_of (and completed_at <= as_of) is used, so a snapshot computed for time t
is reproducible later, even after late-arriving updates, and cannot leak future information.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.ingestion.store import EventStore, _to_utc

FEATURE_COLUMNS = [
    "n_orders_total", "days_since_last_completed_order", "tenure_days",
    "completed_orders_30d", "completed_orders_90d", "completed_orders_180d",
    "net_spend_30d", "net_spend_90d", "net_spend_180d", "average_order_value",
    "visit_gap_mean", "visit_gap_std", "prev_gap_days", "unique_categories", "category_entropy",
    "discount_share", "refund_rate", "order_frequency_trend", "spend_trend", "visit_interval_deviation",
    "delivery_share", "campaigns_received_90d", "campaign_redemptions_90d", "reward_redemptions_180d",
    "loyalty_events_180d",
]
CHURN_FEATURES = [c for c in FEATURE_COLUMNS if c != "tenure_days"] + ["tenure_days"]


@dataclass
class FeatureSnapshot:
    tenant_id: str
    outlet_id: Optional[str]
    as_of: datetime
    frame: pd.DataFrame  # index = customer_id
    data_freshness: Optional[datetime]
    store_version: int
    config_hash: str
    feature_window: str = "180d"

    def has(self, customer_id: str) -> bool:
        return customer_id in self.frame.index


def visit_orders(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime,
                 outlet_id: str | None = None) -> pd.DataFrame:
    """Completed orders of identified customers that count as visits (refund semantics applied)."""
    orders = store.orders_df(tenant_id, as_of, outlet_id).dropna(subset=["customer_id"]).copy()
    if not settings.features.count_fully_refunded_as_visit and not orders.empty:
        full_refund = (orders["status"] == "refunded") | (
            (orders["net_amount"] > 0) & (orders["refund_amount"] >= orders["net_amount"] - 1e-9))
        orders = orders[~full_refund]
    return orders


def build_snapshot(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime,
                   outlet_id: str | None = None) -> FeatureSnapshot:
    as_of = _ensure_utc(as_of)
    t = _to_utc(as_of)
    cfg = settings.features
    orders = visit_orders(store, settings, tenant_id, as_of, outlet_id)
    customers = store.customers(tenant_id)
    freshness = store.data_freshness(tenant_id)
    if freshness is not None and freshness > as_of:
        freshness = as_of  # snapshots for past times never claim data from the future
    if orders.empty:
        frame = pd.DataFrame(columns=FEATURE_COLUMNS, index=pd.Index([], name="customer_id"), dtype=float)
        return FeatureSnapshot(tenant_id, outlet_id, as_of, frame, freshness, store.version(tenant_id),
                               settings.config_hash())

    orders["net_corrected"] = (orders["net_amount"] - orders["refund_amount"]).clip(lower=0)
    orders["age_days"] = (t - orders["completed_at"]).dt.total_seconds() / 86400
    orders["discounted"] = (orders["discount"] > 0).astype(float)
    orders["refunded"] = (orders["refund_amount"] > 0).astype(float)
    orders["delivery"] = (orders["channel"].str.lower() == "delivery").astype(float)

    g = orders.groupby("customer_id")
    f = pd.DataFrame(index=g.size().index)
    f["n_orders_total"] = g.size().astype(float)
    last = g["completed_at"].max()
    first = g["completed_at"].min()
    f["days_since_last_completed_order"] = (t - last).dt.total_seconds() / 86400
    # tenure from the customer record when present, otherwise from the first order
    created = pd.Series({cid: _to_utc(c.created_at) for cid, c in customers.items()}, dtype="datetime64[ns, UTC]") \
        if customers else pd.Series(dtype="datetime64[ns, UTC]")
    start = first.copy()
    if not created.empty:
        common = created.index.intersection(start.index)
        start.loc[common] = pd.concat([created.loc[common], start.loc[common]], axis=1).min(axis=1)
    f["tenure_days"] = (t - start).dt.total_seconds() / 86400

    for w in (30, 90, 180):
        sub = orders[orders["age_days"] <= w]
        f[f"completed_orders_{w}d"] = sub.groupby("customer_id").size().reindex(f.index).fillna(0.0)
        f[f"net_spend_{w}d"] = sub.groupby("customer_id")["net_corrected"].sum().reindex(f.index).fillna(0.0)
    f["average_order_value"] = g["net_corrected"].mean()
    f["discount_share"] = g["discounted"].mean()
    f["refund_rate"] = g["refunded"].mean()
    f["delivery_share"] = g["delivery"].mean()

    # visit gaps
    srt = orders.sort_values(["customer_id", "completed_at"])
    srt["gap"] = srt.groupby("customer_id")["completed_at"].diff().dt.total_seconds() / 86400
    gg = srt.groupby("customer_id")["gap"]
    f["visit_gap_mean"] = gg.mean()
    f["visit_gap_std"] = gg.std()
    f["prev_gap_days"] = gg.apply(lambda s: s.iloc[-1] if len(s) and pd.notna(s.iloc[-1]) else np.nan)

    # category diversity (needs lines)
    lines = store.lines_df(tenant_id, set(orders["event_id"]))
    if not lines.empty:
        lines = lines.merge(orders[["event_id", "customer_id"]], on="event_id")
        cat = lines.groupby(["customer_id", "category_id"])["quantity"].sum().reset_index()
        f["unique_categories"] = cat.groupby("customer_id").size().reindex(f.index).fillna(0.0)
        f["category_entropy"] = cat.groupby("customer_id")["quantity"].apply(_entropy).reindex(f.index).fillna(0.0)
    else:
        f["unique_categories"] = 0.0
        f["category_entropy"] = 0.0

    # trends: last 30d vs previous 60d (per-30d-normalised)
    prev60 = orders[(orders["age_days"] > 30) & (orders["age_days"] <= 90)].groupby("customer_id").size() \
        .reindex(f.index).fillna(0.0) / 2.0
    prev60s = orders[(orders["age_days"] > 30) & (orders["age_days"] <= 90)].groupby("customer_id")["net_corrected"] \
        .sum().reindex(f.index).fillna(0.0) / 2.0
    f["order_frequency_trend"] = ((f["completed_orders_30d"] - prev60) / np.maximum(prev60, 1.0)).clip(-1, 10)
    f["spend_trend"] = ((f["net_spend_30d"] - prev60s) / np.maximum(prev60s, f["average_order_value"])).clip(-1, 10)
    # deviation of current gap from the customer's own norm (z-like)
    f["visit_interval_deviation"] = (
        (f["days_since_last_completed_order"] - f["visit_gap_mean"])
        / np.maximum(f["visit_gap_std"].fillna(f["visit_gap_mean"] * 0.5), 1.0)
    ).clip(-10, 50)

    # campaign / loyalty engagement
    camp = store.campaign_df(tenant_id, as_of)
    f["campaigns_received_90d"] = 0.0
    f["campaign_redemptions_90d"] = 0.0
    if not camp.empty:
        camp = camp[camp["occurred_at"] >= t - pd.Timedelta(days=90)]
        rec = camp[camp["event_type"].isin(["sent", "delivered"])].groupby("customer_id").size()
        red = camp[camp["event_type"] == "redeemed"].groupby("customer_id").size()
        f["campaigns_received_90d"] = rec.reindex(f.index).fillna(0.0)
        f["campaign_redemptions_90d"] = red.reindex(f.index).fillna(0.0)
    loy = store.loyalty_df(tenant_id, as_of)
    f["reward_redemptions_180d"] = 0.0
    f["loyalty_events_180d"] = 0.0
    if not loy.empty:
        loy = loy[loy["occurred_at"] >= t - pd.Timedelta(days=180)]
        f["reward_redemptions_180d"] = loy[loy["event_type"] == "redeem"].groupby("customer_id").size() \
            .reindex(f.index).fillna(0.0)
        f["loyalty_events_180d"] = loy.groupby("customer_id").size().reindex(f.index).fillna(0.0)

    f = f[FEATURE_COLUMNS].astype(float)
    f.index.name = "customer_id"
    return FeatureSnapshot(tenant_id, outlet_id, as_of, f, freshness, store.version(tenant_id),
                           settings.config_hash())


def _entropy(s: pd.Series) -> float:
    p = s.to_numpy(dtype=float)
    p = p / p.sum() if p.sum() > 0 else p
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def snapshot_fingerprint(snapshot: FeatureSnapshot) -> str:
    """Stable hash of a snapshot, used by reproducibility/leakage tests."""
    df = snapshot.frame.sort_index().round(6)
    return hashlib.sha256(df.to_csv().encode()).hexdigest()[:16]
