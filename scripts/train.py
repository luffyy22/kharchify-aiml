"""Run the retraining workflow for one tenant (spec 7.4). Models land in the registry as STAGING; promotion is separate."""
import argparse
import json

from _common import load_store, parse_dt
from src.common.config import Settings
from src.models.registry import ModelRegistry
from src.models.training import train_all

ap = argparse.ArgumentParser()
ap.add_argument("--events", required=True, help="JSONL file or directory of <tenant>.jsonl")
ap.add_argument("--tenant", required=True)
ap.add_argument("--as-of", default=None, help="ISO timestamp; training cutoff (default: now)")
ap.add_argument("--horizons", type=int, nargs="*", default=None)
ap.add_argument("--report", default=None)
a = ap.parse_args()
s = Settings.load()
store = load_store(a.events, s, parse_dt(a.as_of))
rep = train_all(store, s, ModelRegistry(s.artifact_dir), a.tenant, parse_dt(a.as_of), a.horizons)
txt = json.dumps(rep, indent=2, default=str)
if a.report:
    open(a.report, "w").write(txt)
print(txt)
