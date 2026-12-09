"""Item-level report from daily item sales: performance, weekday pattern, forecast. Prints JSON.

Example (sample files, historical as-of because the data ends on 2026-11-17):
  python scripts/menu_report.py --events data/real --tenant tenant_csv_demo --as-of 2026-11-18T00:00:00Z
"""
import argparse
import json

from _common import load_store, parse_dt
from src.common.config import Settings
from src.models.menu_insights import forecast_demand, item_performance, load_menu_data, weekday_pattern

ap = argparse.ArgumentParser()
ap.add_argument("--events", required=True)
ap.add_argument("--tenant", required=True)
ap.add_argument("--as-of", default=None)
ap.add_argument("--window-days", type=int, default=28)
ap.add_argument("--horizon", type=int, default=7)
a = ap.parse_args()
s = Settings.load()
as_of = parse_dt(a.as_of)
st = load_store(a.events, s, as_of)
md = load_menu_data(st, a.tenant, as_of, None, a.window_days)
rep = {"performance": item_performance(md, s.menu, 10), "weekday_pattern": weekday_pattern(md, s.menu),
       "forecast_total": forecast_demand(md, s.menu, a.horizon)}
print(json.dumps(rep, indent=2, default=str))
