"""Knowledge data model (spec 19.6) and trusted user context (spec 19.3)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

import numpy as np
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from src.ingestion.contracts import Id


class Sensitivity(str, Enum):
    public = "public"
    internal = "internal"
    confidential = "confidential"
    restricted = "restricted"


SENSITIVITY_RANK = {"public": 0, "internal": 1, "confidential": 2, "restricted": 3}


class ApprovalStatus(str, Enum):
    draft = "draft"
    approved = "approved"
    retired = "retired"


class DocumentSubmission(BaseModel):
    """What the admin/main platform submits. Access metadata is mandatory (deny by default)."""
    model_config = ConfigDict(extra="forbid")
    document_id: Id
    document_version: str = Field(pattern=r"^\d+(\.\d+){0,2}$")
    source_title: str = Field(min_length=1, max_length=300)
    source_uri: Optional[str] = Field(default=None, max_length=1000)
    content: Optional[str] = None                      # normalized text (md / txt / html)
    content_type: str = "markdown"                     # markdown | text | html
    content_ref: Optional[str] = None                  # file name inside the approved inbox directory
    tenant_scope: str = Field(pattern=r"^(global|tenant)$")
    tenant_id: Optional[Id] = None
    module: str = Field(min_length=1, max_length=60)
    allowed_roles: list[str] = Field(min_length=1)
    allowed_permission_codes: list[str] = []
    allowed_user_groups: list[str] = []
    outlet_scope: list[str] = []                       # empty => tenant-wide
    sensitivity: Sensitivity
    approval_status: ApprovalStatus
    effective_from: Optional[AwareDatetime] = None
    effective_to: Optional[AwareDatetime] = None
    supersedes: Optional[Id] = None                    # document_id this document replaces

    @model_validator(mode="after")
    def _checks(self):
        if self.tenant_scope == "tenant" and not self.tenant_id:
            raise ValueError("tenant_id is required for tenant-scoped documents")
        if self.tenant_scope == "global" and self.tenant_id:
            raise ValueError("global documents must not carry tenant_id")
        if bool(self.content) == bool(self.content_ref):
            raise ValueError("provide exactly one of content or content_ref")
        if self.sensitivity == Sensitivity.restricted and not self.allowed_permission_codes:
            raise ValueError("restricted documents require explicit allowed_permission_codes")
        if self.effective_from and self.effective_to and self.effective_to <= self.effective_from:
            raise ValueError("effective_to must be after effective_from")
        return self


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    document_version: str
    chunk_text: str
    embedding: np.ndarray
    tenant_scope: str
    tenant_id: Optional[str]
    module: str
    allowed_roles: tuple[str, ...]
    allowed_permission_codes: tuple[str, ...]
    allowed_user_groups: tuple[str, ...]
    outlet_scope: tuple[str, ...]
    sensitivity: str
    approval_status: str
    effective_from: Optional[datetime]
    effective_to: Optional[datetime]
    source_uri: Optional[str]
    source_title: str
    section_path: str
    page_or_location: str
    content_hash: str
    indexed_at: datetime
    tokens: frozenset = field(default_factory=frozenset)


@dataclass(frozen=True)
class UserContext:
    """Trusted identity. Only ever built from verified signed claims or the platform's permission service."""
    user_id: str
    tenant_id: str
    role: str
    permissions: tuple[str, ...] = ()
    user_groups: tuple[str, ...] = ()
    outlet_scope: tuple[str, ...] = ()        # explicit outlet ids, or ("*",) for tenant-wide
    session_active: bool = True
    perm_version: str = "0"

    def fingerprint(self) -> str:
        import hashlib
        blob = "|".join([self.tenant_id, self.role, ",".join(sorted(self.permissions)),
                         ",".join(sorted(self.user_groups)), ",".join(sorted(self.outlet_scope)),
                         str(self.session_active), self.perm_version])
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


class ChatAnswerRequestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=128)
    schema_version: str
    tenant_id: Id
    session_id: str = Field(min_length=1, max_length=128)
    claims_token: str = Field(min_length=20, max_length=8000)
    question: str = Field(min_length=1)
    language: Optional[str] = Field(default=None, max_length=10)
