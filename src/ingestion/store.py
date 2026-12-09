"""Tenant-partitioned, point-in-time event store (in-memory, replayable from the JSONL write-ahead log).

All reads are scoped by tenant_id. There is deliberately no cross-tenant accessor.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from threading import RLock
from typing import Optional

import pandas as pd

from .contracts import (
    COMPLETED_STATUSES,
    CampaignEvent,
    ConsentEvent,
    CustomerEvent,
    FeedbackEvent,
    ItemSalesDailyEvent,
    LoyaltyEvent,
    MenuItemEvent,
    OrderEvent,
    OutletEvent,
    RecommendationEvent,
    RewardEvent,
)

ORDER_COLS = [
    "event_id", "order_id", "outlet_id", "customer_id", "occurred_at", "received_at", "created_at",
    "completed_at", "status", "channel", "gross_amount", "net_amount", "discount", "tax", "refund_amount",
]
LINE_COLS = ["event_id", "order_id", "line_id", "item_id", "category_id", "quantity", "net_line_amount", "discount"]
CAMPAIGN_COLS = ["event_id", "campaign_id", "customer_id", "event_type", "occurred_at", "received_at",
                 "channel", "offer_id", "outlet_id", "arm", "randomized"]
LOYALTY_COLS = ["event_id", "customer_id", "event_type", "points_delta", "reward_id", "source_order_id",
                "outlet_id", "status", "occurred_at"]
DT_COLS = ("occurred_at", "received_at", "created_at", "completed_at")


def _to_utc(ts: datetime | pd.Timestamp | None) -> pd.Timestamp | None:
    if ts is None:
        return None
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class TenantData:
    def __init__(self) -> None:
        self.outlets: dict[str, OutletEvent] = {}
        self.customers: dict[str, CustomerEvent] = {}
        self.menu: dict[str, MenuItemEvent] = {}
        self.rewards: dict[str, RewardEvent] = {}
        self.order_versions: dict[str, list[OrderEvent]] = defaultdict(list)
        self.loyalty: list[LoyaltyEvent] = []
        self.campaign: list[CampaignEvent] = []
        self.feedback: list[FeedbackEvent] = []
        self.recommendations: list[RecommendationEvent] = []
        self.item_sales: dict[tuple, list[ItemSalesDailyEvent]] = defaultdict(list)
        self.consent: dict[tuple[str, str], list[ConsentEvent]] = defaultdict(list)
        self.seen_event_ids: set[str] = set()
        self.seen_idempotency: set[str] = set()
        self.version = 0
        self.max_occurred_at: Optional[pd.Timestamp] = None
        self.max_received_at: Optional[pd.Timestamp] = None
        self._cache: dict[str, pd.DataFrame] = {}


class EventStore:
    def __init__(self) -> None:
        self._tenants: dict[str, TenantData] = {}
        self._lock = RLock()

    # ------------------------------------------------------------------ writes
    def _td(self, tenant_id: str) -> TenantData:
        return self._tenants.setdefault(tenant_id, TenantData())

    def is_duplicate(self, tenant_id: str, event_id: str, idempotency_key: str | None) -> bool:
        td = self._tenants.get(tenant_id)
        if td is None:
            return False
        return event_id in td.seen_event_ids or (idempotency_key is not None and idempotency_key in td.seen_idempotency)

    def add(self, ev) -> None:
        with self._lock:
            td = self._td(ev.tenant_id)
            td.seen_event_ids.add(ev.event_id)
            if ev.idempotency_key:
                td.seen_idempotency.add(ev.idempotency_key)
            if isinstance(ev, OrderEvent):
                lst = td.order_versions[ev.order_id]
                lst.append(ev)
                lst.sort(key=lambda e: (e.occurred_at, e.received_at))
            elif isinstance(ev, OutletEvent):
                _upsert(td.outlets, ev.outlet_id, ev)
            elif isinstance(ev, CustomerEvent):
                _upsert(td.customers, ev.customer_id, ev)
            elif isinstance(ev, MenuItemEvent):
                _upsert(td.menu, ev.item_id, ev)
            elif isinstance(ev, RewardEvent):
                _upsert(td.rewards, ev.reward_id, ev)
            elif isinstance(ev, LoyaltyEvent):
                td.loyalty.append(ev)
            elif isinstance(ev, CampaignEvent):
                td.campaign.append(ev)
            elif isinstance(ev, FeedbackEvent):
                # data minimization: free text is never retained
                td.feedback.append(ev.model_copy(update={"text": None}))
            elif isinstance(ev, RecommendationEvent):
                td.recommendations.append(ev)
            elif isinstance(ev, ItemSalesDailyEvent):
                lst = td.item_sales[(ev.outlet_id, ev.business_date, ev.item_id)]
                lst.append(ev)
                lst.sort(key=lambda e: (e.occurred_at, e.received_at))
            elif isinstance(ev, ConsentEvent):
                td.consent[(ev.customer_id, ev.purpose.value)].append(ev)
            o, r = _to_utc(ev.occurred_at), _to_utc(ev.received_at)
            td.max_occurred_at = o if td.max_occurred_at is None else max(td.max_occurred_at, o)
            td.max_received_at = r if td.max_received_at is None else max(td.max_received_at, r)
            td.version += 1
            td._cache.clear()

    # ------------------------------------------------------------------ meta
    def tenants(self) -> list[str]:
        return list(self._tenants)

    def has_tenant(self, tenant_id: str) -> bool:
        return tenant_id in self._tenants

    def version(self, tenant_id: str) -> int:
        td = self._tenants.get(tenant_id)
        return td.version if td else 0

    def data_freshness(self, tenant_id: str) -> Optional[datetime]:
        td = self._tenants.get(tenant_id)
        if not td or td.max_occurred_at is None:
            return None
        return td.max_occurred_at.to_pydatetime()

    def outlet(self, tenant_id: str, outlet_id: str) -> Optional[OutletEvent]:
        td = self._tenants.get(tenant_id)
        return td.outlets.get(outlet_id) if td else None

    def outlets(self, tenant_id: str) -> dict[str, OutletEvent]:
        td = self._tenants.get(tenant_id)
        return dict(td.outlets) if td else {}

    def menu(self, tenant_id: str) -> dict[str, MenuItemEvent]:
        td = self._tenants.get(tenant_id)
        return dict(td.menu) if td else {}

    def rewards(self, tenant_id: str) -> dict[str, RewardEvent]:
        td = self._tenants.get(tenant_id)
        return dict(td.rewards) if td else {}

    def customers(self, tenant_id: str) -> dict[str, CustomerEvent]:
        td = self._tenants.get(tenant_id)
        return dict(td.customers) if td else {}

    # ------------------------------------------------------------------ frames
    def _orders_all(self, tenant_id: str) -> pd.DataFrame:
        td = self._tenants.get(tenant_id)
        if td is None:
            return pd.DataFrame(columns=ORDER_COLS)
        if "orders" not in td._cache:
            rows = []
            for versions in td.order_versions.values():
                for e in versions:
                    rows.append({c: (getattr(e, c).value if c == "status" else getattr(e, c)) for c in ORDER_COLS})
            df = pd.DataFrame(rows, columns=ORDER_COLS)
            for c in DT_COLS:
                df[c] = pd.to_datetime(df[c], utc=True)
            td._cache["orders"] = df
        return td._cache["orders"]

    def orders_df(self, tenant_id: str, as_of: datetime | None = None, outlet_id: str | None = None,
                  completed_only: bool = True) -> pd.DataFrame:
        """Latest known version of each order as of `as_of` (point-in-time, reproducible)."""
        df = self._orders_all(tenant_id)
        if df.empty:
            return df.copy()
        t = _to_utc(as_of)
        if t is not None:
            df = df[df["occurred_at"] <= t]
        df = df.sort_values(["occurred_at", "received_at"]).drop_duplicates("order_id", keep="last")
        if completed_only:
            df = df[df["status"].isin(COMPLETED_STATUSES) & df["completed_at"].notna()]
            if t is not None:
                df = df[df["completed_at"] <= t]
        if outlet_id:
            df = df[df["outlet_id"] == outlet_id]
        return df.reset_index(drop=True)

    def lines_df(self, tenant_id: str, event_ids: set[str] | None = None) -> pd.DataFrame:
        td = self._tenants.get(tenant_id)
        if td is None:
            return pd.DataFrame(columns=LINE_COLS)
        if "lines" not in td._cache:
            rows = []
            for versions in td.order_versions.values():
                for e in versions:
                    for ln in e.lines:
                        rows.append({"event_id": e.event_id, "order_id": e.order_id, "line_id": ln.line_id,
                                     "item_id": ln.item_id, "category_id": ln.category_id,
                                     "quantity": ln.quantity, "net_line_amount": ln.net_line_amount,
                                     "discount": ln.discount})
            td._cache["lines"] = pd.DataFrame(rows, columns=LINE_COLS)
        df = td._cache["lines"]
        return df[df["event_id"].isin(event_ids)].reset_index(drop=True) if event_ids is not None else df.copy()

    def campaign_df(self, tenant_id: str, as_of: datetime | None = None) -> pd.DataFrame:
        td = self._tenants.get(tenant_id)
        if td is None or not td.campaign:
            return pd.DataFrame(columns=CAMPAIGN_COLS)
        if "campaign" not in td._cache:
            rows = [{c: (getattr(e, c).value if hasattr(getattr(e, c), "value") else getattr(e, c))
                     for c in CAMPAIGN_COLS} for e in td.campaign]
            df = pd.DataFrame(rows, columns=CAMPAIGN_COLS)
            df["occurred_at"] = pd.to_datetime(df["occurred_at"], utc=True)
            df["received_at"] = pd.to_datetime(df["received_at"], utc=True)
            td._cache["campaign"] = df
        df = td._cache["campaign"]
        t = _to_utc(as_of)
        return (df[df["occurred_at"] <= t] if t is not None else df).reset_index(drop=True)

    def loyalty_df(self, tenant_id: str, as_of: datetime | None = None) -> pd.DataFrame:
        td = self._tenants.get(tenant_id)
        if td is None or not td.loyalty:
            return pd.DataFrame(columns=LOYALTY_COLS)
        if "loyalty" not in td._cache:
            rows = [{c: (getattr(e, c).value if hasattr(getattr(e, c), "value") else getattr(e, c))
                     for c in LOYALTY_COLS} for e in td.loyalty]
            df = pd.DataFrame(rows, columns=LOYALTY_COLS)
            df["occurred_at"] = pd.to_datetime(df["occurred_at"], utc=True)
            td._cache["loyalty"] = df
        df = td._cache["loyalty"]
        t = _to_utc(as_of)
        return (df[df["occurred_at"] <= t] if t is not None else df).reset_index(drop=True)

    def feedback_count(self, tenant_id: str) -> int:
        td = self._tenants.get(tenant_id)
        return len(td.feedback) if td else 0

    # ------------------------------------------------------------------ aggregated item sales
    def has_item_sales(self, tenant_id: str) -> bool:
        td = self._tenants.get(tenant_id)
        return bool(td and td.item_sales)

    def item_sales_df(self, tenant_id: str, as_of: datetime | None = None, outlet_id: str | None = None) -> pd.DataFrame:
        """Latest version of each (outlet, business_date, item) that had been RECEIVED by `as_of`.

        Aggregates are corrected by re-sending the same business date, so point-in-time correctness is by receipt time:
        a correction that arrived after `as_of` must not change a snapshot computed for `as_of`."""
        cols = ["outlet_id", "business_date", "item_id", "category_id", "quantity", "unit_price", "net_amount", "occurred_at", "received_at"]
        td = self._tenants.get(tenant_id)
        if td is None or not td.item_sales:
            return pd.DataFrame(columns=cols)
        if "item_sales" not in td._cache:
            rows = [{"outlet_id": e.outlet_id, "business_date": e.business_date, "item_id": e.item_id,
                     "category_id": e.category_id, "quantity": e.quantity, "unit_price": e.unit_price,
                     "net_amount": e.net_amount if e.net_amount is not None else e.quantity * e.unit_price,
                     "occurred_at": e.occurred_at, "received_at": e.received_at}
                    for versions in td.item_sales.values() for e in versions]
            df = pd.DataFrame(rows, columns=cols)
            df["business_date"] = pd.to_datetime(df["business_date"])
            df["occurred_at"] = pd.to_datetime(df["occurred_at"], utc=True)
            df["received_at"] = pd.to_datetime(df["received_at"], utc=True)
            td._cache["item_sales"] = df
        df = td._cache["item_sales"]
        t = _to_utc(as_of)
        if t is not None:
            df = df[df["received_at"] <= t]
        df = df.sort_values(["occurred_at", "received_at"]).drop_duplicates(["outlet_id", "business_date", "item_id"], keep="last")
        if outlet_id:
            df = df[df["outlet_id"] == outlet_id]
        return df.reset_index(drop=True)

    def recommendations_df(self, tenant_id: str) -> pd.DataFrame:
        td = self._tenants.get(tenant_id)
        cols = ["recommendation_id", "customer_id", "kind", "target_id", "event_type", "occurred_at", "outlet_id", "model_version"]
        if td is None or not td.recommendations:
            return pd.DataFrame(columns=cols)
        rows = [{c: (getattr(e, c).value if hasattr(getattr(e, c), "value") else getattr(e, c)) for c in cols}
                for e in td.recommendations]
        df = pd.DataFrame(rows, columns=cols)
        df["occurred_at"] = pd.to_datetime(df["occurred_at"], utc=True)
        return df

    # ------------------------------------------------------------------ privacy: erasure & retention
    def erase_customer(self, tenant_id: str, customer_id: str) -> dict:
        """Right-to-erasure by pseudonymous customer ID: personal events are deleted; orders are kept for the
        restaurant's accounting but anonymised (customer_id -> null). Caches are invalidated so features and any
        later training sets no longer contain the customer."""
        with self._lock:
            td = self._tenants.get(tenant_id)
            if td is None:
                return {"customer_events_removed": 0, "orders_anonymised": 0}
            n_orders = 0
            for oid, versions in td.order_versions.items():
                for i, e in enumerate(versions):
                    if e.customer_id == customer_id:
                        versions[i] = e.model_copy(update={"customer_id": None})
                        n_orders += 1
            removed = 0
            if customer_id in td.customers:
                del td.customers[customer_id]
                removed += 1
            for name in ("loyalty", "campaign", "feedback", "recommendations"):
                lst = getattr(td, name)
                keep = [e for e in lst if e.customer_id != customer_id]
                removed += len(lst) - len(keep)
                setattr(td, name, keep)
            for k in [k for k in td.consent if k[0] == customer_id]:
                removed += len(td.consent.pop(k))
            td.version += 1
            td._cache.clear()
            return {"customer_events_removed": removed, "orders_anonymised": n_orders}

    def apply_retention(self, tenant_id: str, max_age_days: int, now: datetime | None = None) -> dict:
        """Drop events older than the retention window (orders: by latest version time)."""
        with self._lock:
            td = self._tenants.get(tenant_id)
            if td is None:
                return {"removed": 0}
            cutoff = (_to_utc(now) or pd.Timestamp.now(tz="UTC")) - pd.Timedelta(days=max_age_days)
            removed = 0
            for oid in [o for o, v in td.order_versions.items() if _to_utc(v[-1].occurred_at) < cutoff]:
                removed += len(td.order_versions.pop(oid))
            for key in [k for k, v in td.item_sales.items() if _to_utc(v[-1].occurred_at) < cutoff]:
                removed += len(td.item_sales.pop(key))
            for name in ("loyalty", "campaign", "feedback", "recommendations"):
                lst = getattr(td, name)
                keep = [e for e in lst if _to_utc(e.occurred_at) >= cutoff]
                removed += len(lst) - len(keep)
                setattr(td, name, keep)
            td.version += 1
            td._cache.clear()
            return {"removed": removed, "cutoff": cutoff.isoformat()}

    # ------------------------------------------------------------------ consent
    def consent_status(self, tenant_id: str, customer_id: str, purpose: str, channel: str | None,
                       as_of: datetime | None = None) -> str:
        """'granted' | 'withdrawn' | 'unknown'. Consent is never inferred from purchases or phone presence."""
        td = self._tenants.get(tenant_id)
        if td is None:
            return "unknown"
        t = _to_utc(as_of) or pd.Timestamp.now(tz="UTC")
        evs = [e for e in td.consent.get((customer_id, purpose), [])
               if (channel is None or e.channel.value in (channel, "any")) and _to_utc(e.captured_at) <= t]
        if not evs:
            return "unknown"
        last = max(evs, key=lambda e: (_to_utc(e.captured_at), _to_utc(e.occurred_at)))
        if last.status.value == "withdrawn":
            return "withdrawn"
        if last.withdrawn_at is not None and _to_utc(last.withdrawn_at) <= t:
            return "withdrawn"
        return "granted"


def _upsert(d: dict, key: str, ev) -> None:
    cur = d.get(key)
    if cur is None or ev.occurred_at >= cur.occurred_at:
        d[key] = ev
