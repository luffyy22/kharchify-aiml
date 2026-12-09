"""Feature drift (PSI against training reference), data freshness and model-health summaries."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.ingestion.store import EventStore


def psi_vs_reference(ref: dict, frame: pd.DataFrame) -> dict[str, float]:
    out = {}
    for feat, r in ref.items():
        if feat not in frame:
            continue
        edges = np.array(r["edges"])
        exp = np.clip(np.array(r["expected"]), 1e-4, None)
        v = frame[feat].dropna().to_numpy(float)
        if len(v) < 20:
            continue
        act = np.clip(np.histogram(v, edges)[0] / len(v), 1e-4, None)
        out[feat] = round(float(np.sum((act - exp) * np.log(act / exp))), 4)
    return out


def drift_report(ref: dict, frame: pd.DataFrame, settings: Settings) -> dict:
    psis = psi_vs_reference(ref, frame)
    cfg = settings.monitoring
    alerts = {k: v for k, v in psis.items() if v >= cfg.psi_alert}
    warns = {k: v for k, v in psis.items() if cfg.psi_warn <= v < cfg.psi_alert}
    status = "alert" if alerts else "warn" if warns else "ok"
    return {"status": status, "psi": psis, "alerts": alerts, "warnings": warns, "n_rows": int(len(frame))}


def freshness_report(store: EventStore, tenant_id: str, settings: Settings, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    fresh = store.data_freshness(tenant_id)
    if fresh is None:
        return {"status": "no_data", "data_freshness": None, "age_hours": None}
    age = (now - fresh).total_seconds() / 3600
    return {"status": "stale" if age > settings.features.max_data_staleness_hours else "ok",
            "data_freshness": fresh.isoformat(), "age_hours": round(age, 2),
            "threshold_hours": settings.features.max_data_staleness_hours}
