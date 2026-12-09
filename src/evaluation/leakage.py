"""Leakage and split-validity checks (spec 5.2 / 7.4)."""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from src.common.config import Settings
from src.common.types import LeakageError
from src.features.compute import build_snapshot, snapshot_fingerprint
from src.ingestion.store import EventStore


def assert_time_split_valid(train_dates, val_dates, test_dates, horizon_days: int) -> None:
    """Splits must be strictly chronological and separated by >= horizon (label look-ahead) days."""
    for a, b, name in ((train_dates, val_dates, "train/val"), (val_dates, test_dates, "val/test")):
        if len(a) == 0 or len(b) == 0:
            raise LeakageError(f"empty split in {name}")
        gap = (min(b) - max(a)).days
        if gap < horizon_days:
            raise LeakageError(f"{name} embargo {gap}d is shorter than label horizon {horizon_days}d")


def assert_no_future_features(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime,
                              outlet_id: str | None = None) -> str:
    """Recompute a snapshot from a store containing ONLY events occurring up to as_of and compare fingerprints.

    If the full-store snapshot differs, features used information from after as_of.
    """
    from src.ingestion.pipeline import Ingestor
    from src.ingestion.contracts import EVENT_ADAPTER

    full = snapshot_fingerprint(build_snapshot(store, settings, tenant_id, as_of, outlet_id))
    trunc_store = EventStore()
    ing = Ingestor(trunc_store, settings, now_fn=lambda: as_of + timedelta(days=3650))
    td = store._tenants[tenant_id]
    events = []
    for versions in td.order_versions.values():
        events += [e for e in versions if e.occurred_at <= as_of]
    events += [e for e in td.loyalty if e.occurred_at <= as_of]
    events += [e for e in td.campaign if e.occurred_at <= as_of]
    events += list(td.customers.values()) + list(td.menu.values()) + list(td.outlets.values())
    ing.ingest([e.model_dump(mode="json") for e in events], tenant_scope=None, write_log=False)
    trunc = snapshot_fingerprint(build_snapshot(trunc_store, settings, tenant_id, as_of, outlet_id))
    if full != trunc:
        raise LeakageError("snapshot changes when events after as_of are removed: future information is leaking")
    return full


def assert_labels_after_observation(dataset: pd.DataFrame, horizon_days: int) -> None:
    if "obs_date" not in dataset or "label_window_end" not in dataset:
        raise LeakageError("dataset lacks obs_date / label_window_end")
    delta = (dataset["label_window_end"] - dataset["obs_date"]).dt.days
    if (delta != horizon_days).any():
        raise LeakageError("label window length differs from the declared horizon")
