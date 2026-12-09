"""Retrieval gateway: authorize -> filtered vector search -> lexical rerank -> re-authorize -> conflict check."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

import numpy as np

from src.common.config import KnowledgeConfig

from .ingest import Embedder, tokens
from .models import UserContext
from .policy import AccessFilter, AccessPolicy
from .store import DocumentRegistry, Scored, VectorIndex

_NUM = re.compile(r"\d+(?:\.\d+)?%?")


@dataclass
class Retrieval:
    results: list[Scored] = field(default_factory=list)
    candidates: int = 0
    dropped_post_check: int = 0
    conflicts: list[dict] = field(default_factory=list)


class RetrievalGateway:
    def __init__(self, cfg: KnowledgeConfig, policy: AccessPolicy, index: VectorIndex, registry: DocumentRegistry,
                 embedder: Embedder) -> None:
        self.cfg, self.policy, self.index, self.registry, self.embedder = cfg, policy, index, registry, embedder

    def retrieve(self, query: str, user: UserContext, fresh_user: Callable[[], Optional[UserContext]] | None = None,
                 now: datetime | None = None) -> Retrieval:
        now = now or datetime.now(timezone.utc)
        qt = set(tokens(query))
        out = Retrieval()
        if not qt:
            return out
        qvec = self.embedder.embed([query])[0]
        cands = self.index.search(qvec, AccessFilter(self.policy, user, now), self.cfg.top_k)   # pre-retrieval filter
        out.candidates = len(cands)
        denom = sum(self.index.idf(t) for t in qt) or 1.0
        for s in cands:
            s.lexical = sum(self.index.idf(t) for t in qt & s.chunk.tokens) / denom
            s.score = 0.4 * max(s.cosine, 0.0) + 0.6 * s.lexical
        cands = [s for s in cands if s.score >= self.cfg.min_score]
        cands.sort(key=lambda s: -s.score)
        cands = cands[: self.cfg.max_context_chunks]
        # post-retrieval re-authorization against LIVE permissions and CURRENT document status
        live = fresh_user() if fresh_user else user
        kept = []
        for s in cands:
            c = s.chunk
            if live is None or not self.registry.is_current(c.document_id, c.document_version) \
                    or not self.policy.allowed(c, live, now):
                out.dropped_post_check += 1
                continue
            kept.append(s)
        out.results = kept
        out.conflicts = self._conflicts(kept)
        return out

    def _conflicts(self, kept: list[Scored]) -> list[dict]:
        found = []
        for i in range(len(kept)):
            for j in range(i + 1, len(kept)):
                a, b = kept[i].chunk, kept[j].chunk
                if a.document_id == b.document_id:
                    continue
                union = a.tokens | b.tokens
                jac = len(a.tokens & b.tokens) / len(union) if union else 0
                na, nb = set(_NUM.findall(a.chunk_text)), set(_NUM.findall(b.chunk_text))
                if jac >= 0.25 and na and nb and na != nb and not (na <= nb or nb <= na):
                    found.append({"results": [i, j],
                                  "note": "Two approved documents give different figures for what looks like the same topic; "
                                          "no supersession is recorded, so the conflict is unresolved."})
        return found
