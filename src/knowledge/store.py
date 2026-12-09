"""Authoritative document registry + permission-filtered vector index.

The registry (not the index) is the source of truth for document status. The retrieval gateway rechecks it after
search, so a stale index entry (retired/revoked/superseded but not yet removed) can never reach the model context.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock
from typing import Optional

import numpy as np

from .models import Chunk, DocumentSubmission
from .policy import AccessFilter


def vkey(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


@dataclass
class DocRecord:
    submission: DocumentSubmission
    text: str
    content_hash: str
    revoked: bool = False
    revoke_reason: Optional[str] = None
    superseded_by: Optional[str] = None
    ingested_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class DocumentRegistry:
    def __init__(self) -> None:
        self.docs: dict[tuple[str, str], DocRecord] = {}
        self.version = 0                      # bumped on any change that can alter what is retrievable
        self._lock = RLock()

    def put(self, rec: DocRecord) -> None:
        with self._lock:
            self.docs[(rec.submission.document_id, rec.submission.document_version)] = rec
            self.version += 1

    def get(self, doc_id: str, version: str) -> Optional[DocRecord]:
        return self.docs.get((doc_id, version))

    def versions(self, doc_id: str) -> list[str]:
        with self._lock:
            return sorted((v for (d, v) in self.docs if d == doc_id), key=vkey)

    def latest(self, doc_id: str) -> Optional[DocRecord]:
        vs = self.versions(doc_id)
        return self.docs[(doc_id, vs[-1])] if vs else None

    def mark_revoked(self, doc_id: str, version: Optional[str], reason: str) -> list[str]:
        with self._lock:
            hit = []
            for (d, v), rec in self.docs.items():
                if d == doc_id and (version is None or v == version):
                    rec.revoked, rec.revoke_reason = True, reason
                    hit.append(v)
            self.version += 1
            return hit

    def mark_superseded(self, doc_id: str, by: str, except_version: Optional[str] = None) -> list[str]:
        with self._lock:
            hit = []
            for (d, v), rec in self.docs.items():
                if d != doc_id or rec.superseded_by is not None:
                    continue
                if except_version is None or vkey(v) < vkey(except_version):
                    rec.superseded_by = by
                    hit.append(v)
            self.version += 1
            return hit

    def is_current(self, doc_id: str, version: str) -> bool:
        rec = self.docs.get((doc_id, version))
        if rec is None or rec.revoked or rec.superseded_by:
            return False
        if rec.submission.approval_status.value != "approved":
            return False
        approved = [v for v in self.versions(doc_id) if self._live(doc_id, v)]
        return bool(approved) and approved[-1] == version

    def _live(self, doc_id: str, v: str) -> bool:
        r = self.docs[(doc_id, v)]
        return (not r.revoked) and r.superseded_by is None and r.submission.approval_status.value == "approved"


@dataclass
class Scored:
    chunk: Chunk
    cosine: float
    lexical: float = 0.0
    score: float = 0.0


class VectorIndex:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.chunks: list[Chunk] = []
        self._matrix = np.zeros((0, dim), dtype=np.float32)
        self._df: Counter = Counter()
        self._lock = RLock()

    def __len__(self) -> int:
        return len(self.chunks)

    def _rebuild(self) -> None:
        self._matrix = np.vstack([c.embedding for c in self.chunks]) if self.chunks else np.zeros((0, self.dim), np.float32)
        self._df = Counter(t for c in self.chunks for t in c.tokens)

    def add(self, chunks: list[Chunk]) -> None:
        with self._lock:
            self.chunks.extend(chunks)
            self._rebuild()

    def remove(self, document_id: str, version: Optional[str] = None) -> int:
        with self._lock:
            keep = [c for c in self.chunks if not (c.document_id == document_id and (version is None or c.document_version == version))]
            n = len(self.chunks) - len(keep)
            self.chunks = keep
            self._rebuild()
            return n

    def idf(self, token: str) -> float:
        return math.log(1 + (len(self.chunks) + 1) / (1 + self._df.get(token, 0)))

    def search(self, qvec: np.ndarray, access: AccessFilter, k: int) -> list[Scored]:
        """The access filter is MANDATORY and is applied BEFORE any similarity is computed or returned."""
        if not isinstance(access, AccessFilter):
            raise TypeError("an AccessFilter built from a trusted UserContext is required")
        with self._lock:
            idx = [i for i, c in enumerate(self.chunks) if access(c)]
            if not idx:
                return []
            sims = self._matrix[idx] @ qvec
            order = np.argsort(-sims)[: max(k * 4, k)]
            return [Scored(self.chunks[idx[j]], float(sims[j])) for j in order]
