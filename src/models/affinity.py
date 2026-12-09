"""Product & category affinity (spec 5.4): popularity + co-occurrence + recency-weighted customer frequency.

Item-item collaborative filtering is only blended in above `affinity.cf_min_orders` (data gate).
Never recommends unavailable/inactive items. Allergen/dietary claims are out of scope.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from src.common.config import AffinityConfig, Settings
from src.features.compute import visit_orders
from src.ingestion.store import EventStore, _to_utc


@dataclass
class AffinityItem:
    item_id: str
    category_id: str
    affinity_score: float
    reason_codes: list[str]
    evidence: str


@dataclass
class AffinityResult:
    customer_id: str
    status: str
    items: list[AffinityItem]
    categories: list[dict]
    confidence: str
    feature_as_of: datetime
    note: Optional[str] = None


class AffinityModel:
    def __init__(self, tenant_id: str, cfg: AffinityConfig, as_of: datetime) -> None:
        self.tenant_id, self.cfg, self.as_of = tenant_id, cfg, as_of
        self.item_cat: dict[str, str] = {}
        self.available: set[str] = set()
        self.names: dict[str, str] = {}
        self.cust_item_w: dict[str, dict[str, float]] = {}
        self.cust_cat_w: dict[str, dict[str, float]] = {}
        self.cust_orders: dict[str, int] = {}
        self.cust_daypart: dict[str, str] = {}
        self.pop_outlet: dict[str, dict[str, float]] = {}
        self.pop_outlet_daypart: dict[tuple[str, str], dict[str, float]] = {}
        self.cooc: dict[str, dict[str, float]] = {}
        self.cf_sim: Optional[dict[str, dict[str, float]]] = None
        self.pop_global: dict[str, float] = {}
        self.popularity_source = "none"
        self.n_orders = 0
        self.n_lines = 0

    # ------------------------------------------------------------------ fit
    @classmethod
    def fit(cls, store: EventStore, settings: Settings, tenant_id: str, as_of: datetime) -> "AffinityModel":
        cfg = settings.affinity
        m = cls(tenant_id, cfg, as_of)
        menu = store.menu(tenant_id)
        m.item_cat = {i: e.category_id for i, e in menu.items()}
        m.names = {i: (e.name or i) for i, e in menu.items()}
        m.available = {i for i, e in menu.items() if e.active and e.available}
        orders = visit_orders(store, settings, tenant_id, as_of)
        lines = store.lines_df(tenant_id, set(orders["event_id"])) if not orders.empty else None
        if lines is None or lines.empty:
            m._popularity_from_item_sales(store, tenant_id, as_of)     # item-level export only: popularity fallback
            return m
        t = _to_utc(as_of)
        o = orders[["event_id", "customer_id", "outlet_id", "completed_at"]]
        df = lines.merge(o, on="event_id")
        df["age"] = (t - df["completed_at"]).dt.total_seconds() / 86400
        df["w"] = np.power(0.5, df["age"] / cfg.half_life_days) * df["quantity"]
        # daypart in outlet-local time (timestamps stay UTC in storage; converted only here)
        df["daypart"] = _dayparts(df, store, tenant_id)
        m.n_orders, m.n_lines = int(df["event_id"].nunique()), len(df)
        for (cid, iid), w in df.groupby(["customer_id", "item_id"])["w"].sum().items():
            m.cust_item_w.setdefault(cid, {})[iid] = float(w)
        for (cid, cat), w in df.groupby(["customer_id", "category_id"])["w"].sum().items():
            m.cust_cat_w.setdefault(cid, {})[cat] = float(w)
        m.cust_orders = df.groupby("customer_id")["event_id"].nunique().to_dict()
        m.cust_daypart = df.groupby("customer_id")["daypart"].agg(lambda s: s.value_counts().index[0]).to_dict()
        m.popularity_source = "order_lines"
        wg = df.groupby("item_id")["w"].sum()
        m.pop_global = (wg / wg.max()).to_dict()
        for outlet, g in df.groupby("outlet_id"):
            w = g.groupby("item_id")["w"].sum()
            m.pop_outlet[outlet] = (w / w.max()).to_dict()
        for (outlet, dp), g in df.groupby(["outlet_id", "daypart"]):
            w = g.groupby("item_id")["w"].sum()
            m.pop_outlet_daypart[(outlet, dp)] = (w / w.max()).to_dict()
        # basket co-occurrence (lift-style, damped)
        baskets = df.groupby("event_id")["item_id"].apply(lambda s: sorted(set(s)))
        item_n: dict[str, int] = defaultdict(int)
        pair_n: dict[tuple[str, str], int] = defaultdict(int)
        for items in baskets:
            for a in items:
                item_n[a] += 1
            for i, a in enumerate(items):
                for b in items[i + 1:]:
                    pair_n[(a, b)] += 1
        nb = max(len(baskets), 1)
        for (a, b), c in pair_n.items():
            if c < 3:
                continue
            lift = (c / nb) / ((item_n[a] / nb) * (item_n[b] / nb))
            s = float(np.log1p(max(lift - 1.0, 0.0))) * (c / (c + 5.0))
            m.cooc.setdefault(a, {})[b] = s
            m.cooc.setdefault(b, {})[a] = s
        if m.n_orders >= cfg.cf_min_orders:
            m.cf_sim = _item_item_cf(df)
        return m

    def _popularity_from_item_sales(self, store: EventStore, tenant_id: str, as_of: datetime) -> None:
        sales = store.item_sales_df(tenant_id, as_of)
        if sales.empty:
            return
        today = pd.Timestamp(as_of).tz_convert("UTC").tz_localize(None).normalize()
        age = (today - sales["business_date"]).dt.days.clip(lower=0)
        sales = sales.assign(w=np.power(0.5, age / self.cfg.half_life_days) * sales["quantity"])
        wg = sales.groupby("item_id")["w"].sum()
        self.pop_global = (wg / wg.max()).to_dict()
        for outlet, g in sales.groupby("outlet_id"):
            w = g.groupby("item_id")["w"].sum()
            self.pop_outlet[outlet] = (w / w.max()).to_dict()
        self.popularity_source = "item_sales_daily"
        self.n_lines = int(len(sales))

    # ------------------------------------------------------------------ score
    def recommend(self, customer_id: str, outlet_id: str, candidate_item_ids: list[str] | None = None,
                  top_n: int | None = None, daypart: str | None = None) -> AffinityResult:
        cfg = self.cfg
        top_n = top_n or cfg.default_top_n
        cand = [i for i in (candidate_item_ids or sorted(self.item_cat)) if i in self.item_cat]
        cand = [i for i in cand if i in self.available]            # never recommend unavailable items
        n_ord = self.cust_orders.get(customer_id, 0)
        cust_items = self.cust_item_w.get(customer_id, {})
        cust_cats = self.cust_cat_w.get(customer_id, {})
        dp = daypart or self.cust_daypart.get(customer_id)
        pop = self.pop_outlet_daypart.get((outlet_id, dp)) or self.pop_outlet.get(outlet_id) or self.pop_global or {}
        max_cat = max(cust_cats.values()) if cust_cats else 0.0
        scored: list[AffinityItem] = []
        for iid in cand:
            cat = self.item_cat[iid]
            reasons, evid = [], []
            s_cust = (cust_cats.get(cat, 0.0) / max_cat) if max_cat > 0 else 0.0
            s_cust = 0.7 * s_cust + 0.3 * (cust_items.get(iid, 0.0) / max(max(cust_items.values(), default=0.0), 1e-9))
            if s_cust > 0:
                reasons.append("PREVIOUSLY_ORDERED_CATEGORY")
                evid.append(f"previously ordered from category '{cat}'")
            co = 0.0
            best_pair = None
            for other, w in cust_items.items():
                c = self.cooc.get(iid, {}).get(other, 0.0)
                if c * min(1.0, w) > co:
                    co, best_pair = c * min(1.0, w), other
            co = min(co, 1.0)
            if co > 0.15 and best_pair:
                reasons.append("OFTEN_ORDERED_TOGETHER")
                evid.append(f"often ordered with '{self.names.get(best_pair, best_pair)}'")
            s_pop = float(pop.get(iid, 0.0))
            if s_pop > 0.5:
                reasons.append("POPULAR_IN_DAYPART" if (outlet_id, dp) in self.pop_outlet_daypart else "POPULAR_AT_OUTLET")
                evid.append("popular at this outlet" + (f" around {dp}" if dp else ""))
            cf = 0.0
            if self.cf_sim is not None and cust_items:
                cf = min(sum(self.cf_sim.get(iid, {}).get(o, 0.0) * min(1.0, w) for o, w in cust_items.items()), 1.0)
                if cf > 0.2:
                    reasons.append("SIMILAR_CUSTOMERS")
                    evid.append("customers with similar history ordered it")
            wc, wco, wp = cfg.weight_customer, cfg.weight_cooccurrence, cfg.weight_popularity
            if n_ord == 0:                                          # popularity-only fallback for unknown customers
                score = s_pop
            else:
                score = (wc * s_cust + wco * co + wp * s_pop) / (wc + wco + wp)
                if self.cf_sim is not None:
                    score = 0.8 * score + 0.2 * cf
            scored.append(AffinityItem(iid, cat, round(float(score), 4), reasons, "; ".join(evid) or "no strong signal"))
        scored.sort(key=lambda x: (-x.affinity_score, x.item_id))
        top = scored[:top_n]
        cat_scores: dict[str, float] = defaultdict(float)
        for it in scored:
            cat_scores[it.category_id] = max(cat_scores[it.category_id], it.affinity_score)
        cats = [{"category_id": c, "affinity_score": round(s, 4)}
                for c, s in sorted(cat_scores.items(), key=lambda x: -x[1])]
        conf = "low" if n_ord < 3 else "medium" if n_ord < 8 else "high"
        status, note = "ok", None
        if n_ord == 0:
            src = {"item_sales_daily": "recency-weighted daily item sales", "order_lines": "order lines"}.get(self.popularity_source)
            status = "insufficient_data"
            note = ("No customer-level order history; outlet popularity returned instead" + (f" (computed from {src})." if src else "."))
        return AffinityResult(customer_id, status, top, cats, conf, self.as_of, note)


def _dayparts(df: pd.DataFrame, store: EventStore, tenant_id: str) -> pd.Series:
    out = pd.Series("evening", index=df.index, dtype=object)
    for outlet, idx in df.groupby("outlet_id").groups.items():
        o = store.outlet(tenant_id, outlet)
        tz = o.timezone if o else "UTC"
        h = df.loc[idx, "completed_at"].dt.tz_convert(tz).dt.hour
        out.loc[idx] = np.select([h < 11, h < 16, h < 19], ["morning", "lunch", "afternoon"], "evening")
    return out


def _item_item_cf(df: pd.DataFrame, min_support: int = 5) -> dict[str, dict[str, float]]:
    """Cosine similarity of items over implicit customer-item interactions (only used above the data gate)."""
    mat = df.groupby(["customer_id", "item_id"]).size().unstack(fill_value=0).astype(float)
    X = (mat > 0).astype(float).to_numpy()
    keep = X.sum(axis=0) >= min_support
    cols = mat.columns[keep]
    X = X[:, keep]
    norms = np.sqrt((X ** 2).sum(axis=0)) + 1e-9
    sim = (X.T @ X) / np.outer(norms, norms)
    np.fill_diagonal(sim, 0)
    return {a: {b: float(sim[i, j]) for j, b in enumerate(cols) if sim[i, j] > 0.05} for i, a in enumerate(cols)}
