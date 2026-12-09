"""Audit trail (spec 19.2 step 13). Stores identifiers and hashes, never prompt/answer text."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from typing import Optional


@dataclass
class AuditEntry:
    answer_id: str
    ts: float
    user_id: str
    tenant_id: str
    permission_snapshot: str
    perm_version: str
    session_id: str
    document_ids: list[str]
    chunk_ids: list[str]
    model_version: str
    answer_status: str
    query_hash: str
    flags: list[str] = field(default_factory=list)
    feedback: Optional[int] = None


class AuditLog:
    def __init__(self, path: str | Path | None = None, max_entries: int = 50_000) -> None:
        self.path = Path(path) if path else None
        self.entries: OrderedDict[str, AuditEntry] = OrderedDict()
        self.max_entries = max_entries
        self._lock = Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, **kw) -> AuditEntry:
        e = AuditEntry(answer_id=kw.pop("answer_id", None) or f"ans_{uuid.uuid4().hex[:16]}", ts=time.time(), **kw)
        with self._lock:
            self.entries[e.answer_id] = e
            while len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(e)) + "\n")
        return e

    def add_feedback(self, answer_id: str, user_id: str, tenant_id: str, rating: int) -> bool:
        with self._lock:
            e = self.entries.get(answer_id)
            if not e or e.user_id != user_id or e.tenant_id != tenant_id:
                return False
            e.feedback = rating
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"answer_id": answer_id, "feedback": rating, "ts": time.time()}) + "\n")
            return True

    def get(self, answer_id: str) -> Optional[AuditEntry]:
        return self.entries.get(answer_id)


def qhash(q: str) -> str:
    return hashlib.sha256(q.strip().lower().encode()).hexdigest()[:16]
