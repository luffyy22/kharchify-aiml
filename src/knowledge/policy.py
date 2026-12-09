"""Authorization policy: deny by default, enforced in the retrieval layer on every question."""
from __future__ import annotations

from datetime import datetime, timezone

from src.common.config import KnowledgeConfig

from .models import SENSITIVITY_RANK, Chunk, UserContext


class AccessPolicy:
    def __init__(self, cfg: KnowledgeConfig) -> None:
        self.cfg = cfg

    def allowed(self, c: Chunk, u: UserContext, now: datetime | None = None) -> bool:
        now = now or datetime.now(timezone.utc)
        # --- identity / session (deny when missing or ambiguous)
        if not u.session_active or not u.user_id or not u.tenant_id or not u.role:
            return False
        # --- publication status and effective dates
        if c.approval_status != "approved":
            return False
        if c.effective_from and c.effective_from > now:
            return False
        if c.effective_to and c.effective_to <= now:
            return False
        # --- tenant: mandatory, derived only from the trusted context
        if c.tenant_scope == "tenant":
            if not c.tenant_id or c.tenant_id != u.tenant_id:
                return False
        elif c.tenant_scope != "global":
            return False
        # --- document grants (all must hold; empty role list = ambiguous = deny)
        if not c.allowed_roles or u.role not in c.allowed_roles:
            return False
        if c.allowed_permission_codes and not set(c.allowed_permission_codes) & set(u.permissions):
            return False
        if c.allowed_user_groups and not set(c.allowed_user_groups) & set(u.user_groups):
            return False
        # --- outlet scope
        if c.outlet_scope:
            if "*" not in u.outlet_scope and not set(c.outlet_scope) & set(u.outlet_scope):
                return False
        # --- global role policy (least privilege)
        if self.cfg.enforce_role_module_policy:
            pol = self.cfg.role_policy.get(u.role)
            if pol is None:
                return False
            mods = pol.get("modules", [])
            if "*" not in mods and c.module not in mods:
                return False
            if SENSITIVITY_RANK[c.sensitivity] > SENSITIVITY_RANK[pol.get("max_sensitivity", "public")]:
                # restricted/confidential above the role cap only via the explicit grant already checked above
                if not (c.allowed_permission_codes and set(c.allowed_permission_codes) & set(u.permissions)):
                    return False
        elif c.sensitivity == "restricted" and not (set(c.allowed_permission_codes) & set(u.permissions)):
            return False
        if c.sensitivity == "restricted" and not (set(c.allowed_permission_codes) & set(u.permissions)):
            return False
        return True


class AccessFilter:
    """Mandatory argument of VectorIndex.search: built ONLY from a trusted UserContext, never from request fields."""

    def __init__(self, policy: AccessPolicy, user: UserContext, now: datetime | None = None) -> None:
        self.policy, self.user, self.now = policy, user, now or datetime.now(timezone.utc)

    def __call__(self, chunk: Chunk) -> bool:
        return self.policy.allowed(chunk, self.user, self.now)
