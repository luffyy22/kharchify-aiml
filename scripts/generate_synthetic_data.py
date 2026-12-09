"""Write synthetic restaurant events (v1.0 contract) as JSONL. NOT real data; for demos, tests and CI only."""
import argparse
import json
from pathlib import Path

from _common import parse_dt  # noqa: F401
from src.evaluation.synthetic import generate_tenant_events

ap = argparse.ArgumentParser()
ap.add_argument("--tenant", default="tenant_demo")
ap.add_argument("--customers", type=int, default=1200)
ap.add_argument("--days", type=int, default=420)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default="data/synthetic")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
ev = generate_tenant_events(a.tenant, a.customers, a.days, seed=a.seed)
with open(out / f"{a.tenant}.jsonl", "w") as f:
    for e in ev:
        f.write(json.dumps(e) + "\n")
print(f"wrote {len(ev)} events to {out / (a.tenant + '.jsonl')}")
