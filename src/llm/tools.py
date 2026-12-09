"""Read-only, allow-listed analytics functions that return typed aggregates with definitions.

The LLM (or the deterministic planner) can ONLY call functions registered in TOOL_SPECS. There is no SQL, no
free-form data access, and results never contain customer-level identifiers or contact details.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.common.types import SEGMENTS, segment_id
from src.features.compute import visit_orders
from src.models.campaign import VALID, estimate_uplift
from src.models.segmentation import segment_customers
from src.ranking.filters import RewardCandidate
from src.ranking.rewards import RewardHistory, rank_rewards


@dataclass
class MetricResult:
    tool: str
    status: str                     # ok | insufficient_data
    values: Any
    definition: str
    period: dict
    outlet_scope: str
    comparison_baseline: Optional[str]
    sample_size: int
    caveats: list[str] = field(default_factory=list)
    data_freshness: Optional[str] = None

    def numbers(self) -> list[float]:
        out: list[float] = []

        def walk(x):
            if isinstance(x, bool):
                return
            if isinstance(x, (int, float)) and np.isfinite(x):
                out.append(float(x))
            elif isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, (list, tuple)):
                for v in x:
                    walk(v)

        walk(self.values)
        out.append(float(self.sample_size))
        return out


TOOL_SPECS = {
    "segment_visit_trends": {"description": "Visits per customer by lifecycle segment, current period vs the previous equal-length period.",
                             "params": {"start": "datetime", "end": "datetime"}},
    "campaign_incremental_repeat_rate": {"description": "Incremental repeat-visit rate of randomized campaigns (treatment vs control).",
                                         "params": {"start": "datetime", "end": "datetime"}},
    "recommended_reward_for_segment": {"description": "Rewards from the catalogue ranked for a lifecycle segment.",
                                       "params": {"segment": "enum", "high_value_only": "bool"}},
    "segment_distribution": {"description": "Customer counts by lifecycle segment.", "params": {}},
    "top_selling_items": {"description": "Best-selling menu items by units in the period (from daily item sales).", "params": {"start": "datetime", "end": "datetime"}},
    "category_revenue_mix": {"description": "Revenue and units by menu category in the period.", "params": {"start": "datetime", "end": "datetime"}},
    "weekday_demand": {"description": "Average units sold per weekday in the period.", "params": {"start": "datetime", "end": "datetime"}},
}


class AnalyticsTools:
    def __init__(self, settings: Settings, store, features, now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self.settings, self.store, self.features, self.now_fn = settings, store, features, now_fn

    def call(self, name: str, tenant_id: str, outlet_scope: list[str] | None, start: datetime, end: datetime,
             **params) -> MetricResult:
        if name not in TOOL_SPECS:
            raise ValueError(f"tool '{name}' is not allow-listed")
        fn = getattr(self, f"_{name}")
        return fn(tenant_id, outlet_scope, start, end, **params)

    # ------------------------------------------------------------------ helpers
    def _scope_label(self, scope: list[str] | None) -> str:
        return "all outlets" if not scope else "outlets: " + ", ".join(sorted(scope))

    def _orders(self, tenant_id: str, scope: list[str] | None, as_of: datetime) -> pd.DataFrame:
        o = visit_orders(self.store, self.settings, tenant_id, as_of)
        if scope:
            o = o[o["outlet_id"].isin(scope)]
        return o

    def _fresh(self, tenant_id: str) -> Optional[str]:
        d = self.store.data_freshness(tenant_id)
        return d.isoformat() if d else None

    def _segments_at(self, tenant_id: str, scope: list[str] | None, at: datetime) -> dict[str, str]:
        outlet = scope[0] if scope and len(scope) == 1 else None
        snap = self.features.snapshot(tenant_id, at, outlet)
        seg = segment_customers(snap.frame, self.settings.segments, at)
        return {c: r.segment_label for c, r in seg.items()}

    # ------------------------------------------------------------------ item-level tools (daily item sales)
    def _sales(self, tenant_id: str, scope: list[str] | None, start: datetime, end: datetime) -> pd.DataFrame:
        df = self.store.item_sales_df(tenant_id, self.now_fn())
        if df.empty:
            return df
        if scope:
            df = df[df["outlet_id"].isin(scope)]
        a = pd.Timestamp(start).tz_localize("UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start).tz_convert("UTC")
        b = pd.Timestamp(end).tz_localize("UTC") if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end).tz_convert("UTC")
        a, b = a.tz_localize(None).normalize(), b.tz_localize(None).normalize()
        return df[(df["business_date"] >= a) & (df["business_date"] <= b)]

    def _item_base(self, tool, tenant_id, scope, start, end, definition, baseline) -> dict:
        return dict(tool=tool, period={"start": start.isoformat(), "end": end.isoformat()}, outlet_scope=self._scope_label(scope),
                    definition=definition, comparison_baseline=baseline, data_freshness=self._fresh(tenant_id))

    def _top_selling_items(self, tenant_id, scope, start, end) -> MetricResult:
        base = self._item_base("top_selling_items", tenant_id, scope, start, end,
                               "Units sold per menu item between the period dates (revenue = quantity x unit price), ranked by units.",
                               "share of all units sold in the same period")
        df = self._sales(tenant_id, scope, start, end)
        total = float(df["quantity"].sum()) if not df.empty else 0.0
        if total < self.settings.llm.min_sample_size:
            return MetricResult(status="insufficient_data", values=[], sample_size=int(total),
                                caveats=["Not enough item-level sales in this period."], **base)
        names = {i: (m.name or i) for i, m in self.store.menu(tenant_id).items()}
        g = df.groupby("item_id").agg(units=("quantity", "sum"), revenue=("net_amount", "sum")).reset_index()
        g = g.sort_values(["units", "item_id"], ascending=[False, True]).head(5)
        rows = [{"rank": i + 1, "item": names.get(r.item_id, r.item_id), "units": int(r.units), "revenue": round(float(r.revenue), 2),
                 "share_of_units_pct": round(float(r.units) / total * 100, 1)} for i, r in enumerate(g.itertuples(index=False))]
        return MetricResult(status="ok", values=rows, sample_size=int(total),
                            caveats=["Item-level sales only: this counts units sold, not unique customers or orders."], **base)

    def _category_revenue_mix(self, tenant_id, scope, start, end) -> MetricResult:
        base = self._item_base("category_revenue_mix", tenant_id, scope, start, end,
                               "Revenue (quantity x unit price) and units by menu category between the period dates.",
                               "share of total revenue in the same period")
        df = self._sales(tenant_id, scope, start, end)
        total = float(df["quantity"].sum()) if not df.empty else 0.0
        if total < self.settings.llm.min_sample_size:
            return MetricResult(status="insufficient_data", values=[], sample_size=int(total),
                                caveats=["Not enough item-level sales in this period."], **base)
        rev = float(df["net_amount"].sum())
        g = df.groupby("category_id").agg(units=("quantity", "sum"), revenue=("net_amount", "sum")).reset_index().sort_values("revenue", ascending=False)
        rows = [{"category": r.category_id.replace("_", " ").title(), "revenue": round(float(r.revenue), 2),
                 "revenue_share_pct": round(float(r.revenue) / rev * 100, 1), "units": int(r.units)} for r in g.itertuples(index=False)]
        return MetricResult(status="ok", values=rows, sample_size=int(total),
                            caveats=["Price is treated as the unit selling price; tax and discounts are unknown."], **base)

    def _weekday_demand(self, tenant_id, scope, start, end) -> MetricResult:
        base = self._item_base("weekday_demand", tenant_id, scope, start, end,
                               "Average units sold per trading day, grouped by weekday, between the period dates.",
                               "average across all weekdays in the same period")
        df = self._sales(tenant_id, scope, start, end)
        days = int(df["business_date"].nunique()) if not df.empty else 0
        need = self.settings.menu.min_days_for_weekday_pattern
        if days < need:
            return MetricResult(status="insufficient_data", values=[], sample_size=int(df["quantity"].sum()) if not df.empty else 0,
                                caveats=[f"Need at least {need} trading days in the period (have {days})."], **base)
        daily = df.groupby("business_date")["quantity"].sum()
        g = daily.groupby(daily.index.dayofweek).agg(["mean", "size"])
        names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        rows = sorted(({"weekday": names[i], "avg_units": round(float(r["mean"]), 1), "days_observed": int(r["size"])} for i, r in g.iterrows()),
                      key=lambda x: -x["avg_units"])
        return MetricResult(status="ok", values=rows, sample_size=int(df["quantity"].sum()),
                            caveats=[f"Each weekday has only {min(r['days_observed'] for r in rows)}-{max(r['days_observed'] for r in rows)} "
                                     "observed days; small differences are noise."], **base)

    # ------------------------------------------------------------------ tools
    def _segment_visit_trends(self, tenant_id, scope, start, end) -> MetricResult:
        span = end - start
        prev_start = start - span
        orders = self._orders(tenant_id, scope, end)
        base = dict(tool="segment_visit_trends", period={"start": start.isoformat(), "end": end.isoformat()},
                    outlet_scope=self._scope_label(scope),
                    definition="Completed orders per customer in the period, by lifecycle segment as of the period start; "
                               "fully refunded orders excluded. Change = current minus previous period of equal length.",
                    comparison_baseline=f"previous period {prev_start.date()} to {start.date()}",
                    data_freshness=self._fresh(tenant_id))
        if orders.empty or orders["completed_at"].min() > pd.Timestamp(prev_start):
            return MetricResult(status="insufficient_data", values=[], sample_size=0,
                                caveats=["The comparison period has no (or incomplete) order history."], **base)
        seg = self._segments_at(tenant_id, scope, start)
        cur = orders[(orders["completed_at"] > pd.Timestamp(start)) & (orders["completed_at"] <= pd.Timestamp(end))]
        prv = orders[(orders["completed_at"] > pd.Timestamp(prev_start)) & (orders["completed_at"] <= pd.Timestamp(start))]
        s = pd.Series(seg, name="segment")
        rows, caveats, total_n = [], [], 0
        for label, ids in s.groupby(s).groups.items():
            n = len(ids)
            if n < self.settings.llm.min_sample_size:
                caveats.append(f"Segment '{label}' omitted: only {n} customers (minimum {self.settings.llm.min_sample_size}).")
                continue
            c = cur[cur["customer_id"].isin(ids)].groupby("customer_id").size().reindex(ids).fillna(0).mean()
            p = prv[prv["customer_id"].isin(ids)].groupby("customer_id").size().reindex(ids).fillna(0).mean()
            rows.append({"segment": label, "customers": int(n), "visits_per_customer_current": round(float(c), 3),
                         "visits_per_customer_previous": round(float(p), 3),
                         "change": round(float(c - p), 3),
                         "change_pct": round(float((c - p) / p * 100), 1) if p > 0 else None})
            total_n += n
        rows.sort(key=lambda r: r["change"])
        if not rows:
            return MetricResult(status="insufficient_data", values=[], sample_size=0,
                                caveats=caveats or ["No segment has enough customers."], **base)
        caveats.append("Segments are assigned at the start of the period, so customers who lapsed during it are included.")
        return MetricResult(status="ok", values=rows, sample_size=total_n, caveats=caveats, **base)

    def _campaign_incremental_repeat_rate(self, tenant_id, scope, start, end) -> MetricResult:
        camp = self.store.campaign_df(tenant_id, self.now_fn())
        base = dict(tool="campaign_incremental_repeat_rate", period={"start": start.isoformat(), "end": end.isoformat()},
                    outlet_scope=self._scope_label(scope),
                    definition="Intent-to-treat difference in the share of assigned customers who placed a completed order "
                               "within the outcome window, treatment minus randomized control.",
                    comparison_baseline="randomized control group of the same campaign", data_freshness=self._fresh(tenant_id))
        if camp.empty:
            return MetricResult(status="insufficient_data", values=[], sample_size=0,
                                caveats=["No campaign events are available."], **base)
        a = camp[(camp["event_type"] == "assigned") & (camp["occurred_at"] >= pd.Timestamp(start)) & (camp["occurred_at"] <= pd.Timestamp(end))]
        rows, caveats, n_total = [], [], 0
        for cid in sorted(a["campaign_id"].unique()):
            est = estimate_uplift(self.store, self.settings, tenant_id, cid, self.now_fn())
            if est.validity_status in VALID and est.uplift_estimate:
                u = est.uplift_estimate["incremental_conversion"]
                rows.append({"campaign_id": cid, "incremental_repeat_rate_pct_points": round(u["value"] * 100, 2),
                             "ci_low_pct_points": round(u["ci_low"] * 100, 2), "ci_high_pct_points": round(u["ci_high"] * 100, 2),
                             "treatment_customers": est.sample_size["treatment"], "control_customers": est.sample_size["control"]})
                n_total += est.sample_size["treatment"] + est.sample_size["control"]
            else:
                caveats.append(f"Campaign '{cid}' cannot be measured causally ({est.validity_status}).")
        if not rows:
            return MetricResult(status="insufficient_data", values=[], sample_size=0,
                                caveats=caveats or ["No campaign with a valid randomized holdout in this period."], **base)
        rows.sort(key=lambda r: -r["incremental_repeat_rate_pct_points"])
        for r in rows:
            if r["ci_low_pct_points"] <= 0:
                caveats.append(f"Campaign '{r['campaign_id']}': the interval includes zero, so the effect is uncertain.")
        return MetricResult(status="ok", values=rows, sample_size=n_total, caveats=caveats, **base)

    def _segment_distribution(self, tenant_id, scope, start, end) -> MetricResult:
        seg = self._segments_at(tenant_id, scope, end)
        counts = pd.Series(seg).value_counts().to_dict() if seg else {}
        base = dict(tool="segment_distribution", period={"start": start.isoformat(), "end": end.isoformat()},
                    outlet_scope=self._scope_label(scope), comparison_baseline=None,
                    definition="Customers by lifecycle segment as of the period end.", data_freshness=self._fresh(tenant_id))
        if not seg:
            return MetricResult(status="insufficient_data", values=[], sample_size=0, caveats=["No customer data."], **base)
        rows = [{"segment": k, "customers": int(v)} for k, v in sorted(counts.items(), key=lambda x: -x[1])]
        return MetricResult(status="ok", values=rows, sample_size=len(seg), caveats=[], **base)

    def _recommended_reward_for_segment(self, tenant_id, scope, start, end, segment: str = "Lapsed",
                                        high_value_only: bool = False) -> MetricResult:
        base = dict(tool="recommended_reward_for_segment", period={"start": start.isoformat(), "end": end.isoformat()},
                    outlet_scope=self._scope_label(scope), comparison_baseline="other catalogue rewards for the same customers",
                    definition="Mean ranking score of each active catalogue reward across customers of the segment "
                               "(segment rules + historical redemption + category preference, net of cost). A ranking "
                               "score, not a probability.", data_freshness=self._fresh(tenant_id))
        outlet = scope[0] if scope and len(scope) == 1 else None
        snap = self.features.snapshot(tenant_id, end, outlet)
        segs = segment_customers(snap.frame, self.settings.segments, end)
        ids = [c for c, r in segs.items() if r.segment_label == segment]
        caveats = []
        if high_value_only and ids:
            o = visit_orders(self.store, self.settings, tenant_id, end)
            life = (o["net_amount"] - o["refund_amount"]).groupby(o["customer_id"]).sum()
            cut = life.quantile(0.75) if len(life) else 0
            ids = [c for c in ids if life.get(c, 0) >= cut]
            caveats.append("'High value' = lifetime net spend in the top quartile of this restaurant's customers.")
        if len(ids) < self.settings.llm.min_sample_size:
            return MetricResult(status="insufficient_data", values=[], sample_size=len(ids),
                                caveats=[f"Only {len(ids)} matching customers (minimum {self.settings.llm.min_sample_size})."], **base)
        rewards = [r for r in self.store.rewards(tenant_id).values() if r.active]
        if not rewards:
            return MetricResult(status="insufficient_data", values=[], sample_size=len(ids),
                                caveats=["No active rewards in the catalogue."], **base)
        cands = [RewardCandidate(reward_id=r.reward_id, reward_type=r.reward_type, cost_estimate=r.cost_estimate,
                                 eligible_category_ids=r.eligible_category_ids) for r in rewards]
        seg_map = {c: segs[c].segment_label for c in segs}
        hist = RewardHistory(self.store, self.settings, tenant_id, end, seg_map)
        sample = ids[:200]
        agg: dict[str, list[float]] = {}
        top1: dict[str, int] = {}
        for cid in sample:
            rk = rank_rewards(cid, outlet or "", cands, end, self.settings, segment, snap.frame.loc[cid], None, hist,
                              top_n=len(cands))
            for i, r in enumerate(rk.ranked):
                agg.setdefault(r.reward_id, []).append(r.rank_score)
                if i == 0:
                    top1[r.reward_id] = top1.get(r.reward_id, 0) + 1
        rows = [{"reward_id": k, "mean_rank_score": round(float(np.mean(v)), 3),
                 "top_choice_share_pct": round(top1.get(k, 0) / len(sample) * 100, 1)} for k, v in agg.items()]
        rows.sort(key=lambda r: -r["mean_rank_score"])
        caveats += ["Catalogue rewards are not validated against platform eligibility, budget or consent.",
                    "This is a ranking, not a measured incremental effect."]
        return MetricResult(status="ok", values=rows[:5], sample_size=len(sample), caveats=caveats, **base)


SEGMENT_KEYWORDS = {
    "lapsed": "Lapsed", "at risk": "At Risk", "at-risk": "At Risk", "vip": "High Value/VIP", "high value": "High Value/VIP",
    "high-value": "High Value/VIP", "new": "New", "promising": "Promising", "active regular": "Active Regular",
    "regular": "Active Regular", "discount": "Discount Sensitive", "recovered": "Recovered",
}
