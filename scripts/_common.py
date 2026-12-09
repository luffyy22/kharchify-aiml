from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import Settings  # noqa: E402
from src.ingestion.pipeline import Ingestor, replay_jsonl  # noqa: E402
from src.ingestion.store import EventStore  # noqa: E402


def load_store(path: str, settings: Settings, now: datetime | None = None) -> EventStore:
    """Load a JSONL event file or a directory of <tenant>.jsonl files through the normal validation pipeline."""
    store = EventStore()
    ing = Ingestor(store, settings, now_fn=lambda: now or datetime.now(timezone.utc) + timedelta(days=1))
    p = Path(path)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    for f in files:
        rep = replay_jsonl(ing, f)
        print(f"loaded {f.name}: accepted={rep.accepted} duplicates={rep.duplicates} rejected={len(rep.rejected)}"
              f"{' QUARANTINED' if rep.quarantined else ''}", file=sys.stderr)
    return store


def parse_dt(s: str | None) -> datetime:
    if not s:
        return datetime.now(timezone.utc)
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
