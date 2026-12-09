"""Feature retrieval interface: cached batch snapshots (online retrieval = lookup in the latest snapshot)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from threading import RLock
from typing import Optional

from src.common.config import Settings
from src.ingestion.store import EventStore

from .compute import FeatureSnapshot, build_snapshot


class FeatureService:
    def __init__(self, store: EventStore, settings: Settings) -> None:
        self.store = store
        self.settings = settings
        self._cache: dict[tuple, FeatureSnapshot] = {}
        self._lock = RLock()

    def _bucket(self, as_of: datetime) -> datetime:
        step = self.settings.features.snapshot_granularity_minutes * 60
        ts = int(as_of.timestamp())
        return datetime.fromtimestamp(ts - ts % step, tz=timezone.utc)

    def snapshot(self, tenant_id: str, as_of: datetime | None = None, outlet_id: str | None = None) -> FeatureSnapshot:
        as_of = as_of or datetime.now(timezone.utc)
        if as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=timezone.utc)
        key = (tenant_id, outlet_id, self._bucket(as_of), self.store.version(tenant_id))
        with self._lock:
            snap = self._cache.get(key)
            if snap is None:
                # purge stale cache entries for this tenant
                for k in [k for k in self._cache if k[0] == tenant_id and k[3] != key[3]]:
                    self._cache.pop(k, None)
                if len(self._cache) > 64:
                    self._cache.clear()
                snap = build_snapshot(self.store, self.settings, tenant_id, key[2] if self._is_past(as_of) else as_of,
                                      outlet_id)
                self._cache[key] = snap
            return snap

    @staticmethod
    def _is_past(as_of: datetime) -> bool:
        return as_of < datetime.now(timezone.utc) - timedelta(hours=1)

    def is_stale(self, snap: FeatureSnapshot) -> bool:
        if snap.data_freshness is None:
            return True
        age = snap.as_of - snap.data_freshness
        return age > timedelta(hours=self.settings.features.max_data_staleness_hours)
