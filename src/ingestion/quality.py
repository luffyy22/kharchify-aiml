"""Data-quality checks and minimum-history gating (spec 4.1 / 4.2)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from src.common.config import Settings

from .store import EventStore


@dataclass
class DataQualityReport:
    tenant_id: str
    n_orders: int = 0
    n_customers_with_orders: int = 0
    n_customers_with_2plus_orders: int = 0
    history_days: float = 0.0
    anonymous_order_share: float = 0.0
    zero_amount_share: float = 0.0
    fully_refunded_share: float = 0.0
    late_version_share: float = 0.0
    n_campaign_events: int = 0
    n_menu_items: int = 0
    item_sales_rows: int = 0
    item_sales_days: int = 0
    item_sales_price_changes: int = 0
    orphan_line_items: int = 0
    issues: list[str] = field(default_factory=list)
    meets_descriptive_minimum: bool = False
    meets_predictive_target: bool = False
    data_freshness: Optional[datetime] = None

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["data_freshness"] = self.data_freshness.isoformat() if self.data_freshness else None
        return d


def data_quality_report(store: EventStore, tenant_id: str, as_of: datetime | None = None) -> DataQualityReport:
    r = DataQualityReport(tenant_id=tenant_id)
    if not store.has_tenant(tenant_id):
        r.issues.append("NO_DATA_FOR_TENANT")
        return r
    all_orders = store.orders_df(tenant_id, as_of, completed_only=False)
    done = store.orders_df(tenant_id, as_of)
    r.data_freshness = store.data_freshness(tenant_id)
    r.n_orders = len(done)
    if not all_orders.empty:
        r.anonymous_order_share = float(all_orders["customer_id"].isna().mean())
        r.zero_amount_share = float((all_orders["net_amount"] <= 0).mean())
        r.fully_refunded_share = float((all_orders["status"] == "refunded").mean())
        lag = (all_orders["received_at"] - all_orders["occurred_at"]).dt.total_seconds() / 3600
        r.late_version_share = float((lag > 24).mean())
    if not done.empty:
        known = done.dropna(subset=["customer_id"])
        counts = known.groupby("customer_id").size()
        r.n_customers_with_orders = int(len(counts))
        r.n_customers_with_2plus_orders = int((counts >= 2).sum())
        r.history_days = float((done["completed_at"].max() - done["completed_at"].min()).total_seconds() / 86400)
        lines = store.lines_df(tenant_id, set(done["event_id"]))
        menu = store.menu(tenant_id)
        if not lines.empty and menu:
            r.orphan_line_items = int((~lines["item_id"].isin(set(menu))).sum())
    r.n_menu_items = len(store.menu(tenant_id))
    isales = store.item_sales_df(tenant_id, as_of)
    if not isales.empty:
        r.item_sales_rows = int(len(isales))
        r.item_sales_days = int(isales["business_date"].nunique())
        r.item_sales_price_changes = int((isales.groupby("item_id")["unit_price"].nunique() > 1).sum())
        if r.n_orders == 0:
            r.issues.append("NO_CUSTOMER_LEVEL_DATA_ONLY_ITEM_SALES")
        known = set(store.menu(tenant_id))
        if known and (~isales["item_id"].isin(known)).any():
            r.issues.append("ITEM_SALES_REFERENCE_UNKNOWN_MENU_ITEMS")
    r.n_campaign_events = len(store.campaign_df(tenant_id, as_of))
    if r.anonymous_order_share > 0.5:
        r.issues.append("MORE_THAN_HALF_ORDERS_ANONYMOUS")
    if r.zero_amount_share > 0.05:
        r.issues.append("ZERO_AMOUNT_ORDERS_ABOVE_5_PERCENT")
    if r.orphan_line_items:
        r.issues.append("ORDER_LINES_REFERENCE_UNKNOWN_MENU_ITEMS")
    if r.n_menu_items == 0:
        r.issues.append("NO_MENU_CATALOGUE")
    # 4.2: several weeks suffice for descriptive RFM; 6-12 months is the *planning* target for predictive models.
    r.meets_descriptive_minimum = r.history_days >= 28 and r.n_customers_with_orders >= 20
    r.meets_predictive_target = r.history_days >= 180 and r.n_customers_with_2plus_orders >= 200
    return r


def data_capabilities(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime | None = None) -> dict:
    """Which capabilities the data supplied so far can support, and what to export to unlock the rest."""
    dq = data_quality_report(store, tenant_id, as_of)
    camp = store.campaign_df(tenant_id, as_of)
    randomized = (not camp.empty) and bool((camp[camp["event_type"] == "assigned"]["randomized"] == True).any())  # noqa: E712
    customer_level = dq.n_customers_with_orders >= 20 and dq.history_days >= 28
    menu = settings.menu
    caps = {
        "item_level_analytics": {"available": dq.item_sales_days >= 7 or dq.n_orders > 0,
                                 "basis": f"{dq.item_sales_days} trading days of item sales" if dq.item_sales_days else "order lines"},
        "demand_forecast": {"available": dq.item_sales_days >= menu.forecast_min_days,
                            "needs": f"{menu.forecast_min_days}+ observed trading days (have {dq.item_sales_days})"},
        "popularity_recommendations": {"available": dq.n_menu_items > 0 and (dq.item_sales_days > 0 or dq.n_orders > 0)},
        "customer_segments": {"available": customer_level, "needs": "order-level export with pseudonymous customer_id"},
        "churn_model": {"available": dq.meets_predictive_target, "needs": "6-12 months and 200+ repeat customers"},
        "personalised_recommendations": {"available": customer_level, "needs": "order lines linked to customer_id"},
        "reward_ranking": {"available": customer_level and bool(store.rewards(tenant_id)),
                           "needs": "customer-level orders + reward catalogue (candidates come from the platform)"},
        "campaign_audience_scoring": {"available": customer_level, "needs": "customer-level orders and consent events"},
        "uplift_estimation": {"available": randomized, "needs": "campaign events with randomized control group"},
    }
    missing = []
    if not customer_level:
        missing.append("Order-level export: order_id, completed timestamp, outlet_id, pseudonymous customer_id, line items "
                       "with quantity/price (see docs/data_contract.md).")
    if not store.rewards(tenant_id):
        missing.append("Reward catalogue events (reward_id, type, cost, validity, eligible outlets).")
    if not randomized:
        missing.append("Campaign assignment/send/delivery/redemption events with a randomized holdout.")
    return {"tenant_id": tenant_id, "capabilities": caps, "to_unlock_more": missing, "issues": dq.issues}
