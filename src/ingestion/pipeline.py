"""Ingestion: schema validation -> tenant isolation -> deduplication -> clock sanity -> store (+ write-ahead log)."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional

from pydantic import ValidationError

from src.common.config import Settings

from .contracts import EVENT_ADAPTER
from .store import EventStore

log = logging.getLogger(__name__)
LATE_ARRIVAL_HOURS = 24
CLOCK_SKEW_TOLERANCE = timedelta(minutes=5)
MAX_FUTURE = timedelta(days=1)


@dataclass
class RejectedEvent:
    index: int
    event_id: Optional[str]
    errors: list[str]


@dataclass
class IngestReport:
    accepted: int = 0
    duplicates: int = 0
    late_arrivals: int = 0
    quarantined: bool = False
    rejected: list[RejectedEvent] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "duplicates": self.duplicates,
            "late_arrivals": self.late_arrivals,
            "quarantined": self.quarantined,
            "rejected": [r.__dict__ for r in self.rejected],
        }


class Ingestor:
    def __init__(self, store: EventStore, settings: Settings, log_dir: str | Path | None = None,
                 now_fn=lambda: datetime.now(timezone.utc)) -> None:
        self.store = store
        self.settings = settings
        self.log_dir = Path(log_dir) if log_dir else None
        self.now_fn = now_fn
        self.dead_letters: list[dict] = []  # bounded below; replayable via replay_dead_letters
        self.quarantine: list[dict] = []    # whole batches withheld for review
        self.erased: dict[str, set[str]] = {}   # tenant -> erased customer ids (tombstones; never re-ingested)
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    def ingest(self, raw_events: Iterable[dict], tenant_scope: set[str] | None = None,
               write_log: bool = True) -> IngestReport:
        """tenant_scope=None means unrestricted (internal replay only); API calls always pass a scope.

        Two phases: validate everything, then commit. A batch in which too many events are invalid is quarantined
        as a whole (nothing is committed) so a broken upstream export cannot partially pollute features.
        """
        report = IngestReport()
        now = self.now_fn()
        supported = set(self.settings.api.supported_schema_versions)
        pending: list = []
        seen_ids: set[tuple[str, str]] = set()
        seen_idem: set[tuple[str, str]] = set()
        raws = list(raw_events)
        for i, raw in enumerate(raws):
            eid = raw.get("event_id") if isinstance(raw, dict) else None
            try:
                ev = EVENT_ADAPTER.validate_python(raw)
            except ValidationError as e:
                errs = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()[:10]]
                self._reject(report, i, eid, errs, raw)
                continue
            if ev.schema_version not in supported:
                self._reject(report, i, eid, [f"unsupported schema_version {ev.schema_version}"], raw)
                continue
            if tenant_scope is not None and "*" not in tenant_scope and ev.tenant_id not in tenant_scope:
                self._reject(report, i, eid, ["tenant_not_permitted"], raw, dead_letter=False)
                continue
            if ev.occurred_at > ev.received_at + CLOCK_SKEW_TOLERANCE:
                self._reject(report, i, eid, ["occurred_at is after received_at"], raw)
                continue
            if ev.occurred_at > now + MAX_FUTURE:
                self._reject(report, i, eid, ["occurred_at is in the future"], raw)
                continue
            if getattr(ev, "customer_id", None) and ev.customer_id in self.erased.get(ev.tenant_id, set()):
                self._reject(report, i, eid, ["customer_erased"], raw, dead_letter=False)
                continue
            k_id = (ev.tenant_id, ev.event_id)
            k_idem = (ev.tenant_id, ev.idempotency_key) if ev.idempotency_key else None
            if self.store.is_duplicate(ev.tenant_id, ev.event_id, ev.idempotency_key) or k_id in seen_ids \
                    or (k_idem and k_idem in seen_idem):
                report.duplicates += 1
                continue
            seen_ids.add(k_id)
            if k_idem:
                seen_idem.add(k_idem)
            pending.append(ev)
        cfg = self.settings
        bad = len([r for r in report.rejected if r.errors != ["tenant_not_permitted"]])
        if len(raws) >= cfg.ingestion_quarantine_min_batch and bad / len(raws) >= cfg.ingestion_quarantine_reject_share:
            report.quarantined = True
            self.quarantine.append({"events": raws, "rejected": [r.__dict__ for r in report.rejected], "at": now.isoformat()})
            del self.quarantine[:-20]
            return report
        for ev in pending:
            if ev.received_at - ev.occurred_at > timedelta(hours=LATE_ARRIVAL_HOURS):
                report.late_arrivals += 1
            self.store.add(ev)
            report.accepted += 1
            if self.log_dir and write_log:
                self._append_log(ev.tenant_id, ev.model_dump(mode="json"))
        return report

    def _reject(self, report: IngestReport, i: int, eid, errors: list[str], raw, dead_letter: bool = True) -> None:
        report.rejected.append(RejectedEvent(i, eid, errors))
        if dead_letter and len(self.dead_letters) < 10_000:
            self.dead_letters.append(raw)

    def _append_log(self, tenant_id: str, payload: dict) -> None:
        with open(self.log_dir / f"{tenant_id}.jsonl", "a", encoding="utf-8") as f:  # type: ignore[operator]
            f.write(json.dumps(payload) + "\n")

    def erase_customer(self, tenant_id: str, customer_id: str) -> dict:
        """Erase a customer everywhere this service holds data: store, write-ahead log, tombstone for replays."""
        out = self.store.erase_customer(tenant_id, customer_id)
        self.erased.setdefault(tenant_id, set()).add(customer_id)
        out["log_lines_rewritten"] = 0
        if self.log_dir:
            tomb = self.log_dir / f"{tenant_id}.erasures"
            with open(tomb, "a", encoding="utf-8") as f:
                f.write(customer_id + "\n")
            p = self.log_dir / f"{tenant_id}.jsonl"
            if p.exists():
                kept, changed = [], 0
                for line in p.read_text(encoding="utf-8").splitlines():
                    rec = json.loads(line)
                    if rec.get("customer_id") == customer_id:
                        if rec.get("stream") == "order":
                            rec["customer_id"] = None
                            kept.append(json.dumps(rec))
                        changed += 1
                        continue
                    kept.append(line)
                p.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
                out["log_lines_rewritten"] = changed
        return out

    def replay_dead_letters(self) -> IngestReport:
        """Re-run previously rejected events (e.g. after a contract fix)."""
        pending, self.dead_letters = self.dead_letters, []
        return self.ingest(pending, tenant_scope=None)

    def replay_log_dir(self) -> IngestReport:
        """Rebuild state from the write-ahead log (service start / disaster recovery)."""
        total = IngestReport()
        if not self.log_dir:
            return total
        for t in self.log_dir.glob("*.erasures"):
            self.erased.setdefault(t.name[: -len(".erasures")], set()).update(
                x.strip() for x in t.read_text().splitlines() if x.strip())
        for p in sorted(self.log_dir.glob("*.jsonl")):
            r = replay_jsonl(self, p)
            total.accepted += r.accepted
            total.duplicates += r.duplicates
            total.late_arrivals += r.late_arrivals
            total.rejected += r.rejected
        return total


def replay_jsonl(ingestor: Ingestor, path: str | Path) -> IngestReport:
    def _rows():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)

    return ingestor.ingest(_rows(), tenant_scope=None, write_log=False)
