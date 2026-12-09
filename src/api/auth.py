"""Service-to-service authentication (bearer token -> service identity + permitted tenants) and rate limiting."""
from __future__ import annotations

import hmac
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from threading import Lock

from src.common.config import Settings


class ApiError(Exception):
    def __init__(self, http_status: int, status: str, message: str, errors: list | None = None,
                 request_id: str | None = None) -> None:
        super().__init__(message)
        self.http_status, self.status, self.message = http_status, status, message
        self.errors, self.request_id = errors or [], request_id


@dataclass
class Principal:
    service: str
    tenants: set[str]
    scopes: frozenset = frozenset()

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes or "*" in self.scopes

    def allows(self, tenant_id: str) -> bool:
        return "*" in self.tenants or tenant_id in self.tenants


def authenticate(settings: Settings, authorization: str | None) -> Principal:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise ApiError(401, "validation_error", "Missing bearer token.")
    token = authorization[7:].strip()
    for known, info in settings.service_tokens.items():
        if hmac.compare_digest(known.encode(), token.encode()):
            return Principal(info.get("service", "unknown"), set(info.get("tenants", [])), frozenset(info.get("scopes", [])))
    raise ApiError(401, "validation_error", "Invalid service credentials.")


class RateLimiter:
    """Per-tenant sliding one-minute window."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = Lock()

    def check(self, tenant_id: str, now: float | None = None) -> None:
        now = now if now is not None else time.monotonic()
        with self._lock:
            q = self._hits[tenant_id]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                raise ApiError(429, "validation_error", "Rate limit exceeded for this tenant.")
            q.append(now)
