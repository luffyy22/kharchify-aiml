"""Request/response schemas (API schema version 1.0). Requests are strict (unknown fields are rejected)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from src.ingestion.contracts import CustomerId, Id
from src.knowledge.models import DocumentSubmission
from src.ranking.filters import RewardCandidate

API_SCHEMA_VERSION = "1.0"


class _Req(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=128)
    schema_version: str
    tenant_id: Id
    outlet_id: Optional[Id] = None
    as_of: Optional[AwareDatetime] = None


class _Batch(_Req):
    customer_ids: list[CustomerId] = Field(min_length=1)
    page_size: Optional[int] = Field(default=None, ge=1)
    cursor: Optional[str] = None


class SegmentsScoreRequest(_Batch):
    pass


class ChurnScoreRequest(_Batch):
    horizon_days: Optional[int] = None


class RewardsRankRequest(_Req):
    customer_id: CustomerId
    outlet_id: Id
    candidates: list[RewardCandidate] = Field(min_length=1, max_length=50)
    objective: Literal["retention", "revenue", "margin"] = "retention"
    top_n: int = Field(default=5, ge=1, le=20)
    customer_budget: Optional[float] = Field(default=None, ge=0)


class ProductsAffinityRequest(_Req):
    customer_id: CustomerId
    outlet_id: Id
    candidate_item_ids: Optional[list[Id]] = Field(default=None, max_length=500)
    top_n: int = Field(default=10, ge=1, le=50)
    daypart: Optional[Literal["morning", "lunch", "afternoon", "evening"]] = None


class OfferContext(BaseModel):
    model_config = ConfigDict(extra="forbid")
    offer_id: Optional[Id] = None
    reward_type: Optional[str] = None
    channel: Optional[Literal["whatsapp", "sms", "email", "push"]] = None


class AudienceScoreRequest(_Batch):
    campaign_objective: Literal["retention", "reactivation", "revenue", "engagement"] = "retention"
    offer_context: OfferContext = Field(default_factory=OfferContext)


class UpliftEstimateRequest(_Req):
    campaign_id: Id
    treatment_arm: str = "treatment"
    control_arm: str = "control"
    outcome_window_days: int = Field(default=14, ge=1, le=90)
    margin_rate: Optional[float] = Field(default=None, gt=0, le=1)
    offer_cost_per_redemption: Optional[float] = Field(default=None, ge=0)
    expected_treatment_share: Optional[float] = Field(default=None, gt=0, lt=1)


class DateRange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: AwareDatetime
    end: AwareDatetime


class InsightsQueryRequest(_Req):
    user_role: str
    outlet_scope: Optional[list[Id]] = None
    question: str
    date_range: DateRange


class IngestRequest(_Req):
    events: list[dict[str, Any]] = Field(min_length=1, max_length=5000)


class ErrorEnvelope(BaseModel):
    request_id: Optional[str] = None
    status: str
    message: str
    errors: list[Any] = []


class ResponseEnvelope(BaseModel):
    """Common envelope for all scoring responses."""
    request_id: str
    tenant_id: str
    schema_version: str
    status: str
    scored_at: datetime
    feature_as_of: Optional[datetime] = None
    data_freshness: Optional[datetime] = None
    results: list[dict[str, Any]] = []
    next_cursor: Optional[str] = None
    caveats: list[str] = []


# ------------------------------------------------------------------ shared chatbot / knowledge (spec section 19)
class KnowledgeIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=128)
    schema_version: str
    tenant_id: Id                      # the scope the caller operates in ("global" documents need a wildcard credential)
    document: DocumentSubmission


class KnowledgeReindexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=128)
    schema_version: str
    tenant_id: Id
    document_id: Id
    version: Optional[str] = None
    metadata_patch: Optional[dict[str, Any]] = None
    force: bool = False


class KnowledgeRevokeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=128)
    schema_version: str
    tenant_id: Id
    document_id: Id
    version: Optional[str] = None
    reason: str = Field(min_length=3, max_length=300)


class ChatFeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=128)
    schema_version: str
    tenant_id: Id
    answer_id: str
    claims_token: str = Field(min_length=20, max_length=8000)
    rating: int = Field(ge=1, le=5)


class PrivacyEraseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=128)
    schema_version: str
    tenant_id: Id
    customer_id: CustomerId
    reason: str = Field(min_length=3, max_length=200)


# ------------------------------------------------------------------ item-level analytics (daily item sales)
class MenuPerformanceRequest(_Req):
    window_days: Optional[int] = Field(default=None, ge=7, le=365)    # anchored at the last observed trading day
    top_n: int = Field(default=10, ge=1, le=50)
    category_id: Optional[Id] = None


class MenuForecastRequest(_Req):
    horizon_days: int = Field(default=7, ge=1, le=14)
    level: Literal["total", "category", "item"] = "total"
    target_id: Optional[Id] = None
