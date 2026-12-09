"""Data-quality monitors beyond ingestion validation (spec section 12)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.ingestion.store import EventStore


def volume_anomaly(store: EventStore, tenant_id: str, now: datetime, lookback_days: int = 28) -> dict:
    o = store.orders_df(tenant_id, now)
    if o.empty:
        return {"status": "no_data"}
    days = o["completed_at"].dt.floor("D")
    daily = days.value_counts().sort_index()
    end = pd.Timestamp(now).tz_convert("UTC").floor("D") - pd.Timedelta(days=1)       # last full day
    idx = pd.date_range(end - pd.Timedelta(days=lookback_days), end, freq="D", tz="UTC")
    s = daily.reindex(idx).fillna(0)
    if (s.iloc[:-1] > 0).sum() < 14:
        return {"status": "insufficient_history"}
    base = float(s.iloc[:-1].median())
    last = float(s.iloc[-1])
    ratio = last / base if base > 0 else None
    flagged = ratio is not None and (ratio < 0.3 or ratio > 3.0)
    return {"status": "anomaly" if flagged else "ok", "last_full_day_orders": last, "trailing_median": base,
            "ratio": None if ratio is None else round(ratio, 3)}


def mapping_gaps(store: EventStore, tenant_id: str, now: datetime) -> dict:
    o = store.orders_df(tenant_id, now, completed_only=False)
    if o.empty:
        return {"orders": 0}
    outlets, customers = set(store.outlets(tenant_id)), set(store.customers(tenant_id))
    ident = o.dropna(subset=["customer_id"])
    return {"orders": int(len(o)),
            "unknown_outlet_share": round(float((~o["outlet_id"].isin(outlets)).mean()), 4) if outlets else 1.0,
            "unmapped_customer_share": round(float((~ident["customer_id"].isin(customers)).mean()), 4) if len(ident) else 0.0,
            "anonymous_order_share": round(float(o["customer_id"].isna().mean()), 4)}


def refund_lag(store: EventStore, tenant_id: str) -> dict:
    td = store._tenants.get(tenant_id)
    if td is None:
        return {"n": 0}
    lags = []
    for versions in td.order_versions.values():
        refunds = [v for v in versions if v.status.value in ("refunded", "partially_refunded")]
        done = [v for v in versions if v.completed_at is not None]
        if refunds and done:
            lags.append((refunds[0].occurred_at - done[0].completed_at).total_seconds() / 86400)
    return {"n": len(lags), "median_days": round(float(np.median(lags)), 2) if lags else None,
            "p90_days": round(float(np.percentile(lags, 90)), 2) if lags else None}


def item_sales_health(store: EventStore, tenant_id: str, now: datetime) -> dict:
    df = store.item_sales_df(tenant_id, now)
    if df.empty:
        return {"status": "no_data"}
    days = sorted(df["business_date"].unique())
    full = pd.date_range(days[0], days[-1], freq="D")
    missing = [d.date().isoformat() for d in full if d not in set(days)]
    daily = df.groupby("business_date")["quantity"].sum()
    last_age = (pd.Timestamp(now).tz_convert("UTC").tz_localize(None).normalize() - days[-1]).days
    anomaly = None
    if len(daily) >= 15:
        base = float(daily.iloc[:-1].median())
        ratio = float(daily.iloc[-1]) / base if base > 0 else None
        anomaly = ratio is not None and (ratio < 0.3 or ratio > 3.0)
    return {"status": "anomaly" if anomaly else "ok", "trading_days": len(days), "first_date": days[0].date().isoformat(),
            "last_date": days[-1].date().isoformat(), "days_since_last_data": int(last_age),
            "missing_calendar_days": missing, "rows": int(len(df)),
            "price_changes": int((df.groupby("item_id")["unit_price"].nunique() > 1).sum())}


def data_health(store: EventStore, tenant_id: str, settings: Settings, now: datetime | None = None) -> dict:
    from src.ingestion.quality import data_quality_report
    from src.monitoring.drift import freshness_report
    now = now or datetime.now(timezone.utc)
    dq = data_quality_report(store, tenant_id, now)
    rep = {"freshness": freshness_report(store, tenant_id, settings, now), "volume": volume_anomaly(store, tenant_id, now),
           "mapping": mapping_gaps(store, tenant_id, now), "refund_lag": refund_lag(store, tenant_id),
           "quality": {k: v for k, v in dq.as_dict().items() if k in ("n_orders", "history_days", "zero_amount_share",
                                                                   "fully_refunded_share", "late_version_share", "issues")}}
    from src.ingestion.quality import data_capabilities
    rep["item_sales"] = item_sales_health(store, tenant_id, now)
    rep["capabilities"] = {k: v["available"] for k, v in data_capabilities(store, settings, tenant_id, now)["capabilities"].items()}
    bad = rep["freshness"]["status"] in ("stale", "no_data") or rep["volume"]["status"] == "anomaly" or bool(dq.issues)
    rep["status"] = "attention" if bad else "ok"
    return rep
