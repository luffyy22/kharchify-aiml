"""CSV adapter: dishes.csv (dish_name, category) + sales.csv (date, item, quantity, price) -> v1.0 contract events.

What this can and cannot represent
* sales.csv has no customer, order or outlet columns, so it becomes **daily item sales** (`item_sales_daily`) for one
  outlet. Orders, customers and consent are NOT invented: customer-level models stay unavailable until an order-level
  export exists.
* `price` is read as the unit selling price (verified: constant per item while quantity varies); tax/discount unknown.
* `date` is the outlet-local trading date; `occurred_at` is the end of that day in the outlet time zone, in UTC.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


class CsvImportError(ValueError):
    pass


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not s:
        raise CsvImportError(f"cannot derive an id from '{name}'")
    return s


@dataclass
class ImportReport:
    sales_rows: int = 0
    dishes: int = 0
    events: int = 0
    business_days: int = 0
    first_date: str = ""
    last_date: str = ""
    missing_calendar_days: list[str] = field(default_factory=list)
    items_not_in_dishes: list[str] = field(default_factory=list)
    dishes_never_sold: list[str] = field(default_factory=list)
    items_with_price_changes: list[str] = field(default_factory=list)
    duplicate_rows_merged: int = 0
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _read(path: str | Path, required: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise CsvImportError(f"{Path(path).name}: missing columns {miss}; found {list(df.columns)}")
    for c in df.columns:
        df[c] = df[c].str.strip()
    return df


def build_events(dishes_path: str | Path, sales_path: str | Path, tenant_id: str, outlet_id: str = "out_main",
                 timezone_name: str = "Asia/Kolkata", currency: str = "INR", region: str = "IN",
                 source_system: str = "csv-import", received_lag_hours: float = 1.0) -> tuple[list[dict], ImportReport]:
    rep = ImportReport()
    dishes = _read(dishes_path, ["dish_name", "category"])
    sales = _read(sales_path, ["date", "item", "quantity", "price"])
    rep.dishes, rep.sales_rows = len(dishes), len(sales)
    if dishes.empty or sales.empty:
        raise CsvImportError("both files must contain rows")
    if (dishes["dish_name"] == "").any() or (dishes["category"] == "").any():
        raise CsvImportError("dishes.csv has blank dish_name or category values")
    if dishes["dish_name"].str.lower().duplicated().any():
        raise CsvImportError("dishes.csv has duplicate dish names: " + ", ".join(dishes.loc[dishes["dish_name"].str.lower().duplicated(), "dish_name"]))
    try:
        sales["date"] = pd.to_datetime(sales["date"], format="%Y-%m-%d", errors="raise").dt.date
        sales["quantity"] = pd.to_numeric(sales["quantity"], errors="raise")
        sales["price"] = pd.to_numeric(sales["price"], errors="raise")
    except Exception as e:  # noqa: BLE001
        raise CsvImportError(f"sales.csv has unparseable values: {e}") from e
    if (sales["quantity"] <= 0).any():
        raise CsvImportError("sales.csv has quantity <= 0")
    if (sales["price"] < 0).any():
        raise CsvImportError("sales.csv has negative prices")

    ids = {n: slugify(n) for n in dishes["dish_name"]}
    if len(set(ids.values())) != len(ids):
        raise CsvImportError("two dish names map to the same id after normalisation")
    cat_of = dict(zip(dishes["dish_name"], dishes["category"]))
    unknown = sorted(set(sales["item"]) - set(cat_of))
    rep.items_not_in_dishes = unknown
    for n in unknown:
        ids[n] = slugify(n)
        cat_of[n] = "Uncategorized"
    if unknown:
        rep.warnings.append(f"{len(unknown)} sales items are not in dishes.csv; they are imported as category 'Uncategorized'.")
    # merge duplicate (date, item) rows: same price -> add quantities; different price -> keep as an error
    dup = sales.duplicated(["date", "item"], keep=False)
    if dup.any():
        g = sales[dup].groupby(["date", "item"])["price"].nunique()
        if (g > 1).any():
            raise CsvImportError("the same item appears twice on one date with different prices")
        rep.duplicate_rows_merged = int(dup.sum() - len(g))
        sales = sales.groupby(["date", "item"], as_index=False).agg(quantity=("quantity", "sum"), price=("price", "first"))
        rep.warnings.append(f"merged {rep.duplicate_rows_merged} duplicate (date, item) rows by summing quantity.")
    pc = sales.groupby("item")["price"].nunique()
    rep.items_with_price_changes = sorted(pc[pc > 1].index)
    rep.dishes_never_sold = sorted(set(dishes["dish_name"]) - set(sales["item"]))
    days = sorted(set(sales["date"]))
    rep.business_days, rep.first_date, rep.last_date = len(days), str(days[0]), str(days[-1])
    full = pd.date_range(days[0], days[-1], freq="D").date
    rep.missing_calendar_days = [str(d) for d in full if d not in set(days)]
    if rep.missing_calendar_days:
        rep.warnings.append(f"{len(rep.missing_calendar_days)} calendar days have no rows (closed days or missing data); "
                            "they are treated as missing, not as zero sales.")

    tz = ZoneInfo(timezone_name)
    last_price = sales.sort_values("date").groupby("item")["price"].last().to_dict()
    events: list[dict] = []
    t_menu = datetime.combine(days[0], time(0, 0), tzinfo=tz).astimezone(timezone.utc) - timedelta(days=1)

    def iso(dt: datetime) -> str:
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def mk(stream: str, key: str, occurred: datetime, **kw) -> dict:
        eid = "csv-" + hashlib.sha1(f"{tenant_id}|{stream}|{key}".encode()).hexdigest()[:20]
        d = {"stream": stream, "event_id": eid, "schema_version": "1.0", "tenant_id": tenant_id, "occurred_at": iso(occurred),
             "received_at": iso(occurred + timedelta(hours=received_lag_hours)), "source_system": source_system}
        d.update(kw)
        return d

    events.append(mk("outlet", outlet_id, t_menu, outlet_id=outlet_id, timezone=timezone_name, currency=currency,
                     region=region, business_type="restaurant"))
    for name in ids:
        price = last_price.get(name)
        events.append(mk("menu_item", ids[name], t_menu, item_id=ids[name], category_id=slugify(cat_of[name]), name=name,
                         price=None if price is None else float(price), active=True, available=True, tags=[cat_of[name]]))
    for r in sales.itertuples(index=False):
        end_of_day = datetime.combine(r.date, time(23, 59, 59), tzinfo=tz)
        # content-addressed id: re-importing identical rows is a no-op; a corrected row becomes a new, later version
        key = f"{outlet_id}|{r.date}|{ids[r.item]}|{r.quantity}|{r.price}"
        events.append(mk("item_sales_daily", key, end_of_day, outlet_id=outlet_id, business_date=str(r.date),
                         item_id=ids[r.item], category_id=slugify(cat_of[r.item]), quantity=float(r.quantity),
                         unit_price=float(r.price), net_amount=float(r.quantity * r.price)))
    rep.events = len(events)
    return events, rep
