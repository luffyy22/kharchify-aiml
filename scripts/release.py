"""Approval-gated model release: list | shadow | canary | production | rollback."""
import argparse
import json

from _common import parse_dt  # noqa: F401
from src.common.config import Settings
from src.models.registry import ModelRegistry

ap = argparse.ArgumentParser()
ap.add_argument("action", choices=["list", "shadow", "canary", "production", "rollback"])
ap.add_argument("--tenant", required=True)
ap.add_argument("--model", help="e.g. churn_h30")
ap.add_argument("--version")
ap.add_argument("--approved-by")
ap.add_argument("--canary-percent", type=int, default=10)
a = ap.parse_args()
reg = ModelRegistry(Settings.load().artifact_dir)
if a.action == "list":
    print(json.dumps(reg.list_models(a.tenant), indent=2, default=str))
elif a.action == "rollback":
    print("production is now:", reg.rollback(a.tenant, a.model))
else:
    meta = reg.promote(a.tenant, a.model, a.version, a.action, a.approved_by, a.canary_percent)
    print(json.dumps({k: meta.get(k) for k in ("version", "stage", "approved_by", "shadow_passed")}, indent=2))
