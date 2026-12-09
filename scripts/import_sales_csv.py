"""Convert dishes.csv + sales.csv into contract events (JSONL) and print a validation report.

Example:
  python scripts/import_sales_csv.py --dishes data/samples/dishes.csv --sales data/samples/sales.csv \
      --tenant tenant_csv_demo --outlet out_main --timezone Asia/Kolkata --out data/real/tenant_csv_demo.jsonl
Then: uvicorn ... (the service replays <data_dir>/<tenant>.jsonl at start) or POST the events to /v1/ingest/events.
"""
import argparse
import json
from pathlib import Path

from _common import parse_dt  # noqa: F401
from src.ingestion.csv_adapter import CsvImportError, build_events

ap = argparse.ArgumentParser()
ap.add_argument("--dishes", required=True)
ap.add_argument("--sales", required=True)
ap.add_argument("--tenant", required=True)
ap.add_argument("--outlet", default="out_main")
ap.add_argument("--timezone", default="Asia/Kolkata")
ap.add_argument("--currency", default="INR")
ap.add_argument("--out", required=True)
a = ap.parse_args()
try:
    events, rep = build_events(a.dishes, a.sales, a.tenant, a.outlet, a.timezone, a.currency)
except CsvImportError as e:
    raise SystemExit(f"IMPORT FAILED: {e}")
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w") as f:
    for e in events:
        f.write(json.dumps(e) + "\n")
print(json.dumps(rep.as_dict(), indent=2))
print(f"wrote {len(events)} events to {out}")
