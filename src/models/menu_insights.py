"""Item-level analytics from daily item sales (no customer identity required).

* Item/category performance: units, revenue, ABC class, price tier, price-based menu quadrant, trend (with a
  significance check), slow movers.
* Weekday demand pattern with the number of observed days per weekday.
* Daily demand forecast: rolling-origin backtest of simple methods; a seasonal method is used only if it beats the
  overall-mean baseline by `menu.forecast_min_improvement` (WAPE), otherwise the baseline is served.

Honest limits: no cost/margin data (so quadrants are price-based, not margin-based), a short history cannot support
seasonality beyond weekday effects, and a missing calendar day is treated as missing, never as zero.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from src.common.config import MenuConfig, Settings
from src.ingestion.store import EventStore

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@dataclass
class MenuData:
    sales: pd.DataFrame           # latest version per (outlet, date, item), restricted to the window
    full: pd.DataFrame            # everything up to as_of (for forecasting)
    names: dict[str, str]
    catalogue: dict[str, str]     # item_id -> category_id for every menu item (incl. never sold)
    period_start: Optional[pd.Timestamp]
    period_end: Optional[pd.Timestamp]
    observed_days: int
    notes: list[str] = field(default_factory=list)


def load_menu_data(store: EventStore, tenant_id: str, as_of: datetime, outlet_id: str | None = None,
                   window_days: int | None = None) -> MenuData:
    full = store.item_sales_df(tenant_id, as_of, outlet_id)
    menu = store.menu(tenant_id)
    names = {i: (m.name or i) for i, m in menu.items()}
    catalogue = {i: m.category_id for i, m in menu.items() if m.active}
    if full.empty:
        return MenuData(full, full, names, catalogue, None, None, 0, ["No item-level sales are available for this scope."])
    end = full["business_date"].max()
    start = full["business_date"].min() if not window_days else max(full["business_date"].min(), end - pd.Timedelta(days=window_days - 1))
    win = full[(full["business_date"] >= start) & (full["business_date"] <= end)]
    return MenuData(win, full, names, catalogue, start, end, int(win["business_date"].nunique()), [])


def _class_abc(cum_share: float, a: float, b: float) -> str:
    return "A" if cum_share <= a else "B" if cum_share <= b else "C"


# ====================================================================== performance
def item_performance(md: MenuData, cfg: MenuConfig, top_n: int = 10, category: str | None = None) -> dict:
    if md.sales.empty:
        return {"status": "insufficient_data", "caveats": md.notes}
    s = md.sales
    if category:
        s = s[s["category_id"] == category]
        if s.empty:
            return {"status": "insufficient_data", "caveats": [f"No sales for category '{category}' in this period."]}
    days = int(s["business_date"].nunique())
    g = s.groupby("item_id").agg(units=("quantity", "sum"), revenue=("net_amount", "sum"), days_sold=("business_date", "nunique"),
                                 unit_price=("unit_price", "last"), category_id=("category_id", "last")).reset_index()
    tot_units, tot_rev = float(g["units"].sum()), float(g["revenue"].sum())
    g = g.sort_values(["revenue", "item_id"], ascending=[False, True]).reset_index(drop=True)
    g["revenue_share"] = g["revenue"] / tot_rev
    g["cum_share"] = g["revenue_share"].cumsum()
    # a class is decided by where the item STARTS in the cumulative curve, so the top item is always class A
    g["abc_class"] = [_class_abc(c - r, cfg.abc_a_share, cfg.abc_b_share) for c, r in zip(g["cum_share"], g["revenue_share"])]
    g["units_rank"] = g["units"].rank(ascending=False, method="min").astype(int)
    g["revenue_rank"] = np.arange(1, len(g) + 1)
    g["avg_units_per_selling_day"] = g["units"] / g["days_sold"]
    # price tier relative to the item's own category
    q = g.groupby("category_id")["unit_price"].transform
    g["price_tier"] = np.where(g["unit_price"] <= q(lambda x: x.quantile(1 / 3)), "budget",
                               np.where(g["unit_price"] >= q(lambda x: x.quantile(2 / 3)), "premium", "mid"))
    # price-based quadrant inside each category (no cost data => not a margin analysis)
    g["category_units_share"] = g["units"] / g.groupby("category_id")["units"].transform("sum")
    n_in_cat = g.groupby("category_id")["item_id"].transform("count")
    pop_hi = g["category_units_share"] >= (1.0 / n_in_cat)
    price_hi = g["unit_price"] >= g.groupby("category_id")["unit_price"].transform("median")
    g["quadrant"] = np.select([pop_hi & price_hi, pop_hi & ~price_hi, ~pop_hi & price_hi], ["star", "plowhorse", "puzzle"], "dog")
    trend = _trends(md, cfg)
    rows = []
    for r in g.itertuples(index=False):
        t = trend.get(r.item_id, {"direction": "insufficient_data"})
        rows.append({"item_id": r.item_id, "name": md.names.get(r.item_id, r.item_id), "category_id": r.category_id,
                     "units": int(r.units), "revenue": round(float(r.revenue), 2), "revenue_share": round(float(r.revenue_share), 4),
                     "revenue_rank": int(r.revenue_rank), "units_rank": int(r.units_rank), "abc_class": r.abc_class,
                     "days_sold": int(r.days_sold), "avg_units_per_selling_day": round(float(r.avg_units_per_selling_day), 2),
                     "unit_price": float(r.unit_price), "price_tier": r.price_tier, "price_based_quadrant": r.quadrant, "trend": t})
    by_units = sorted(rows, key=lambda x: (-x["units"], x["item_id"]))
    sold = set(g["item_id"])
    unsold = sorted(i for i in md.catalogue if i not in sold and (not category or md.catalogue[i] == category))
    cats = g.groupby("category_id").agg(units=("units", "sum"), revenue=("revenue", "sum"), items_sold=("item_id", "count"),
                                        avg_unit_price=("unit_price", "mean")).reset_index().sort_values("revenue", ascending=False)
    cat_rows = []
    for c in cats.itertuples(index=False):
        in_menu = sum(1 for k, v in md.catalogue.items() if v == c.category_id)
        cat_rows.append({"category_id": c.category_id, "units": int(c.units), "revenue": round(float(c.revenue), 2),
                         "revenue_share": round(float(c.revenue) / tot_rev, 4), "units_share": round(float(c.units) / tot_units, 4),
                         "items_sold": int(c.items_sold), "items_on_menu": in_menu or int(c.items_sold),
                         "avg_unit_price": round(float(c.avg_unit_price), 2)})
    caveats = ["Quadrants are price-based (popularity vs price within category): item costs are unknown, so this is not a margin analysis.",
               "Price is read as the unit selling price; tax and discounts are unknown.",
               "Class A/B/C is by cumulative revenue share (A up to %.0f%%, B up to %.0f%%)." % (cfg.abc_a_share * 100, cfg.abc_b_share * 100)]
    if md.observed_days < 28:
        caveats.append(f"Only {md.observed_days} trading days of data; rankings can move with more history.")
    abc_counts = pd.Series([r["abc_class"] for r in rows]).value_counts().to_dict()
    return {"status": "ok",
            "period": {"start": md.period_start.date().isoformat(), "end": md.period_end.date().isoformat(), "trading_days": days},
            "totals": {"units": int(tot_units), "revenue": round(tot_rev, 2), "items_sold": int(len(g)),
                       "items_on_menu": len(md.catalogue) or int(len(g))},
            "top_items_by_units": by_units[:top_n], "top_items_by_revenue": rows[:top_n],
            "bottom_items_by_revenue": rows[::-1][:top_n], "categories": cat_rows, "abc_summary": abc_counts,
            "no_sales_in_period": [{"item_id": i, "name": md.names.get(i, i), "category_id": md.catalogue[i]} for i in unsold],
            "rising": [r for r in rows if r["trend"]["direction"] == "rising"][:top_n],
            "falling": [r for r in rows if r["trend"]["direction"] == "falling"][:top_n],
            "caveats": caveats}


def _trends(md: MenuData, cfg: MenuConfig) -> dict[str, dict]:
    """Last N days vs the N days before (relative to the last observed date), flagged only if statistically distinguishable."""
    if md.sales.empty:
        return {}
    n = cfg.trend_window_days
    end = md.period_end
    cur = md.sales[md.sales["business_date"] > end - pd.Timedelta(days=n)]
    prv = md.sales[(md.sales["business_date"] <= end - pd.Timedelta(days=n)) & (md.sales["business_date"] > end - pd.Timedelta(days=2 * n))]
    if prv["business_date"].nunique() < n * 0.8:
        return {}
    a = cur.groupby("item_id")["quantity"].sum()
    b = prv.groupby("item_id")["quantity"].sum()
    out = {}
    for item in set(a.index) | set(b.index):
        ca, cb = float(a.get(item, 0)), float(b.get(item, 0))
        if ca + cb < cfg.trend_min_units:
            out[item] = {"direction": "insufficient_data", "units_recent": ca, "units_previous": cb}
            continue
        z = (ca - cb) / np.sqrt(ca + cb)
        ch = (ca - cb) / cb if cb > 0 else None
        big = ch is None or abs(ch) >= cfg.trend_change_threshold
        d = "rising" if (z >= cfg.trend_z and big) else "falling" if (z <= -cfg.trend_z and big) else "stable"
        out[item] = {"direction": d, "units_recent": ca, "units_previous": cb, "change_pct": None if ch is None else round(ch * 100, 1),
                     "z": round(float(z), 2)}
    return out


# ====================================================================== weekday pattern
def weekday_pattern(md: MenuData, cfg: MenuConfig) -> dict:
    if md.full.empty:
        return {"status": "insufficient_data", "caveats": md.notes}
    daily = md.sales.groupby("business_date").agg(units=("quantity", "sum"), revenue=("net_amount", "sum"))
    if len(daily) < cfg.min_days_for_weekday_pattern:
        return {"status": "insufficient_data", "caveats": [f"Need at least {cfg.min_days_for_weekday_pattern} trading days (have {len(daily)})."]}
    daily["weekday"] = daily.index.dayofweek
    g = daily.groupby("weekday").agg(avg_units=("units", "mean"), avg_revenue=("revenue", "mean"), days_observed=("units", "size"))
    rows = [{"weekday": WEEKDAYS[i], "avg_units": round(float(r.avg_units), 1), "avg_revenue": round(float(r.avg_revenue), 2),
             "days_observed": int(r.days_observed)} for i, r in g.iterrows()]
    overall = float(daily["units"].mean())
    for r in rows:
        r["index_vs_average"] = round(r["avg_units"] / overall, 3)
    best = max(rows, key=lambda r: r["avg_units"])
    quiet = min(rows, key=lambda r: r["avg_units"])
    sd = float(daily["units"].std())
    caveats = [f"Each weekday has only {min(r['days_observed'] for r in rows)}-{max(r['days_observed'] for r in rows)} observations; "
               "treat differences below the day-to-day variation as noise."]
    return {"status": "ok", "period": {"start": md.period_start.date().isoformat(), "end": md.period_end.date().isoformat(),
                                       "trading_days": len(daily)},
            "weekdays": rows, "busiest_weekday": best["weekday"], "quietest_weekday": quiet["weekday"],
            "overall_avg_daily_units": round(overall, 1), "daily_units_std": round(sd, 1), "caveats": caveats}


# ====================================================================== forecasting
def _series(md: MenuData, level: str, target: str | None) -> pd.Series:
    full = md.full
    days = pd.Index(sorted(full["business_date"].unique()))          # observed trading days only (gaps stay missing)
    f = full
    if level == "category":
        f = f[f["category_id"] == target]
    elif level == "item":
        f = f[f["item_id"] == target]
    return f.groupby("business_date")["quantity"].sum().reindex(days).fillna(0.0)


def _predict(method: str, hist: pd.Series, day: pd.Timestamp, k: float) -> float:
    overall = float(hist.mean())
    if method == "overall_mean":
        return overall
    if method == "trailing_7_mean":
        return float(hist.iloc[-7:].mean())
    same = hist[hist.index.dayofweek == day.dayofweek].iloc[-4:]
    if method == "weekday_mean":
        return float(same.mean()) if len(same) else overall
    n = len(same)                                                      # weekday_shrunk
    return (same.sum() + k * overall) / (n + k)


METHODS = ["overall_mean", "trailing_7_mean", "weekday_mean", "weekday_shrunk"]


def forecast_demand(md: MenuData, cfg: MenuConfig, horizon_days: int = 7, level: str = "total",
                    target: str | None = None) -> dict:
    if md.full.empty:
        return {"status": "insufficient_data", "caveats": md.notes}
    horizon_days = min(max(horizon_days, 1), cfg.forecast_max_horizon)
    if level in ("category", "item") and not target:
        return {"status": "unsupported_request", "caveats": [f"level '{level}' needs a target id."]}
    if level == "category" and target not in set(md.full["category_id"]):
        return {"status": "insufficient_data", "caveats": [f"Unknown category '{target}'."]}
    if level == "item":
        sold_days = md.full[md.full["item_id"] == target]["business_date"].nunique()
        if sold_days < cfg.item_forecast_min_days_sold:
            return {"status": "insufficient_data",
                    "caveats": [f"Item '{target}' sold on only {sold_days} days (need {cfg.item_forecast_min_days_sold}); a forecast would be noise."]}
    s = _series(md, level, target)
    if len(s) < cfg.forecast_min_days:
        return {"status": "insufficient_data", "caveats": [f"Need at least {cfg.forecast_min_days} observed trading days (have {len(s)})."]}
    # rolling-origin backtest: forecast each day using only earlier data
    rows = []
    for i in range(cfg.forecast_min_train_days, len(s)):
        hist, day = s.iloc[:i], s.index[i]
        rows.append({"day": day, "actual": float(s.iloc[i]), **{m: _predict(m, hist, day, cfg.forecast_shrink_k) for m in METHODS}})
    bt = pd.DataFrame(rows)
    denom = max(float(bt["actual"].abs().sum()), 1e-9)
    metrics = {m: {"wape": round(float((bt[m] - bt["actual"]).abs().sum() / denom), 4),
                   "mae": round(float((bt[m] - bt["actual"]).abs().mean()), 3)} for m in METHODS}
    base = metrics["overall_mean"]["wape"]
    best = min((m for m in METHODS if m != "overall_mean"), key=lambda m: metrics[m]["wape"])
    improvement = (base - metrics[best]["wape"]) / base if base > 0 else 0.0
    chosen = best if improvement >= cfg.forecast_min_improvement else "overall_mean"
    err = (bt["actual"] / bt[chosen].replace(0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan).dropna()
    q10, q90 = (float(err.quantile(0.10)), float(err.quantile(0.90))) if len(err) >= 12 else (None, None)
    start = md.full["business_date"].max() + pd.Timedelta(days=1)
    out_rows = []
    for h in range(horizon_days):
        day = start + pd.Timedelta(days=h)
        p = max(_predict(chosen, s, day, cfg.forecast_shrink_k), 0.0)
        out_rows.append({"date": day.date().isoformat(), "weekday": WEEKDAYS[day.dayofweek], "forecast_units": round(p, 1),
                         "low": None if q10 is None else round(max(p * (1 + q10), 0.0), 1),
                         "high": None if q90 is None else round(p * (1 + q90), 1)})
    caveats = ["Forecast units are demand estimates for the observed menu; they do not know about holidays, promotions, stock-outs or menu changes.",
               "The interval is the empirical 10th-90th percentile of one-day-ahead backtest errors."
               if q10 is not None else "Too few backtest points for a prediction interval."]
    if chosen == "overall_mean":
        caveats.append("No seasonal method beat the overall-mean baseline by the required margin, so the baseline is served.")
    if md.observed_days and len(s) < 35:
        caveats.append(f"Only {len(s)} trading days of history: weekday effects are estimated from {len(s) // 7}-{len(s) // 7 + 1} observations each.")
    return {"status": "ok", "level": level, "target": target, "method": chosen, "horizon_days": horizon_days,
            "history": {"first_date": s.index.min().date().isoformat(), "last_date": s.index.max().date().isoformat(), "observed_days": len(s)},
            "forecast": out_rows,
            "backtest": {"points": int(len(bt)), "metrics": metrics, "baseline": "overall_mean",
                         "improvement_over_baseline": round(float(improvement), 4),
                         "note": "WAPE = sum|error| / sum(actual) over rolling one-day-ahead forecasts using only earlier data."},
            "caveats": caveats}
