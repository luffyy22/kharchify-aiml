"""Signed user claims (HS256, stdlib only). The AI service validates these independently of the caller.

The question text is NEVER parsed for identity, role, tenant or permissions.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Callable, Optional, Protocol

from .models import UserContext

AUDIENCE = "kharchify-ai"


class ClaimsError(Exception):
    pass


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def sign_claims(secret: str, user: UserContext, ttl_s: int = 300, now: float | None = None) -> str:
    """Used by the main platform (and tests) to mint a claims token."""
    now = int(now if now is not None else time.time())
    payload = {"sub": user.user_id, "tenant_id": user.tenant_id, "role": user.role,
               "permissions": list(user.permissions), "user_groups": list(user.user_groups),
               "outlet_scope": list(user.outlet_scope), "session_active": user.session_active,
               "perm_version": user.perm_version, "aud": AUDIENCE, "iat": now, "exp": now + ttl_s}
    head = _b64(json.dumps({"alg": "HS256", "typ": "KCL"}).encode())
    body = _b64(json.dumps(payload, sort_keys=True).encode())
    sig = _b64(hmac.new(secret.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest())
    return f"{head}.{body}.{sig}"


def verify_claims(token: str, secrets: list[str], max_lifetime_s: int = 900, now: float | None = None) -> UserContext:
    if not secrets:
        raise ClaimsError("claims verification is not configured")
    try:
        head_b64, body_b64, sig = token.split(".")
        header = json.loads(_unb64(head_b64))
    except Exception as e:  # noqa: BLE001
        raise ClaimsError("malformed claims token") from e
    if header.get("alg") != "HS256":                      # no 'none' / algorithm confusion
        raise ClaimsError("unsupported claims algorithm")
    ok = any(hmac.compare_digest(_b64(hmac.new(s.encode(), f"{head_b64}.{body_b64}".encode(), hashlib.sha256).digest()), sig)
             for s in secrets)
    if not ok:
        raise ClaimsError("invalid claims signature")
    try:
        p = json.loads(_unb64(body_b64))
    except Exception as e:  # noqa: BLE001
        raise ClaimsError("malformed claims payload") from e
    now = now if now is not None else time.time()
    if p.get("aud") != AUDIENCE:
        raise ClaimsError("wrong audience")
    if not isinstance(p.get("exp"), (int, float)) or not isinstance(p.get("iat"), (int, float)):
        raise ClaimsError("missing iat/exp")
    if p["exp"] < now:
        raise ClaimsError("claims expired")
    if p["iat"] > now + 60 or p["exp"] - p["iat"] > max_lifetime_s:
        raise ClaimsError("claims lifetime invalid")
    for k in ("sub", "tenant_id", "role"):
        if not p.get(k) or not isinstance(p[k], str):
            raise ClaimsError(f"missing claim {k}")
    return UserContext(user_id=p["sub"], tenant_id=p["tenant_id"], role=p["role"],
                       permissions=tuple(p.get("permissions", [])), user_groups=tuple(p.get("user_groups", [])),
                       outlet_scope=tuple(p.get("outlet_scope", [])), session_active=bool(p.get("session_active", False)),
                       perm_version=str(p.get("perm_version", "0")))


class PermissionService(Protocol):
    """The main platform's authoritative permission service (optional live re-check)."""

    def __call__(self, user_id: str, tenant_id: str) -> Optional[UserContext]: ...
