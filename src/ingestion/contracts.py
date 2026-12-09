"""Versioned event contracts (spec section 4). Strict: unknown fields (phone, email, address...) are rejected."""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from typing import Annotated, Any, Literal, Optional, Union
from zoneinfo import ZoneInfo

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    field_validator,
    model_validator,
)

SCHEMA_VERSION = "1.0"
_PHONE = re.compile(r"^\+?\d{10,15}$")


def _utc(v: datetime) -> datetime:
    if v.utcoffset() != timedelta(0):
        raise ValueError("timestamps must be in UTC (offset +00:00 / 'Z')")
    return v.astimezone(timezone.utc)


UTCDateTime = Annotated[AwareDatetime, AfterValidator(_utc)]
Id = Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_\-:.]+$")]


def _not_phone(v: str) -> str:
    if _PHONE.match(v):
        raise ValueError("customer_id must be a stable pseudonymous ID, never a phone number; tokenize upstream")
    return v


CustomerId = Annotated[Id, AfterValidator(_not_phone)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)


class EventBase(_Strict):
    event_id: Id
    schema_version: str
    tenant_id: Id
    occurred_at: UTCDateTime
    received_at: UTCDateTime
    source_system: Id
    idempotency_key: Optional[Id] = None


# ---------------------------------------------------------------- enums
class OrderStatus(str, Enum):
    open = "open"
    completed = "completed"
    cancelled = "cancelled"
    partially_refunded = "partially_refunded"
    refunded = "refunded"


COMPLETED_STATUSES = {"completed", "partially_refunded", "refunded"}


class LoyaltyEventType(str, Enum):
    enroll = "enroll"
    earn = "earn"
    redeem = "redeem"
    expire = "expire"
    adjust = "adjust"


class LoyaltyStatus(str, Enum):
    pending = "pending"
    posted = "posted"
    reversed = "reversed"


class CampaignEventType(str, Enum):
    assigned = "assigned"
    sent = "sent"
    delivered = "delivered"
    viewed = "viewed"
    clicked = "clicked"
    redeemed = "redeemed"


class Arm(str, Enum):
    treatment = "treatment"
    control = "control"
    none = "none"  # targeted without a randomized design


class ConsentPurpose(str, Enum):
    marketing = "marketing"
    analytics = "analytics"
    personalization = "personalization"


class ConsentChannel(str, Enum):
    whatsapp = "whatsapp"
    sms = "sms"
    email = "email"
    push = "push"
    any = "any"


class ConsentStatus(str, Enum):
    granted = "granted"
    withdrawn = "withdrawn"


# ---------------------------------------------------------------- events
class OutletEvent(EventBase):
    stream: Literal["outlet"]
    outlet_id: Id
    timezone: str
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
    region: str
    business_type: str

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"unknown IANA timezone: {v}") from e
        return v


class CustomerEvent(EventBase):
    stream: Literal["customer"]
    customer_id: CustomerId
    created_at: UTCDateTime
    preferred_language: Optional[str] = None


class MenuItemEvent(EventBase):
    stream: Literal["menu_item"]
    item_id: Id
    category_id: Id
    name: Optional[str] = None
    price: Optional[float] = Field(default=None, ge=0)   # null = price unknown (e.g. dish never sold in the export)
    active: bool = True
    available: bool = True
    tags: list[str] = []
    ingredients: Optional[list[str]] = None
    allergens: Optional[list[str]] = None  # only if maintained/verified by the platform


class OrderLine(_Strict):
    line_id: Id
    item_id: Id
    category_id: Id
    quantity: float = Field(gt=0)
    net_line_amount: float = Field(ge=0)
    discount: float = Field(default=0, ge=0)
    modifiers: list[str] = []


class OrderEvent(EventBase):
    """Order header + lines. A later event with the same order_id supersedes earlier ones (e.g. refund)."""

    stream: Literal["order"]
    order_id: Id
    outlet_id: Id
    customer_id: Optional[CustomerId] = None
    created_at: UTCDateTime
    completed_at: Optional[UTCDateTime] = None
    status: OrderStatus
    channel: str
    gross_amount: float = Field(ge=0)
    net_amount: float = Field(ge=0)
    discount: float = Field(default=0, ge=0)
    tax: float = Field(default=0, ge=0)
    refund_amount: float = Field(default=0, ge=0)
    lines: list[OrderLine] = []

    @model_validator(mode="after")
    def _checks(self) -> "OrderEvent":
        if self.completed_at is not None and self.completed_at < self.created_at:
            raise ValueError("completed_at precedes created_at")
        if self.status.value in COMPLETED_STATUSES and self.completed_at is None:
            raise ValueError(f"status '{self.status.value}' requires completed_at")
        if self.refund_amount > self.gross_amount + 1e-6:
            raise ValueError("refund_amount exceeds gross_amount")
        return self


class LoyaltyEvent(EventBase):
    stream: Literal["loyalty"]
    customer_id: CustomerId
    event_type: LoyaltyEventType
    points_delta: int = 0
    reward_id: Optional[Id] = None
    source_order_id: Optional[Id] = None
    outlet_id: Optional[Id] = None
    status: LoyaltyStatus = LoyaltyStatus.posted


class RewardEvent(EventBase):
    stream: Literal["reward"]
    reward_id: Id
    reward_type: str
    description: str = ""
    cost_estimate: float = Field(ge=0)
    value_estimate: Optional[float] = Field(default=None, ge=0)
    active: bool = True
    active_from: Optional[UTCDateTime] = None
    active_to: Optional[UTCDateTime] = None
    eligible_outlets: list[Id] = []  # empty => all outlets
    eligible_item_ids: list[Id] = []
    eligible_category_ids: list[Id] = []
    constraints: dict[str, Any] = {}


class CampaignEvent(EventBase):
    stream: Literal["campaign"]
    campaign_id: Id
    customer_id: CustomerId
    event_type: CampaignEventType
    channel: Optional[str] = None
    offer_id: Optional[Id] = None
    outlet_id: Optional[Id] = None
    arm: Optional[Arm] = None
    randomized: Optional[bool] = None  # platform declares whether assignment was random


class FeedbackEvent(EventBase):
    stream: Literal["feedback"]
    feedback_id: Id
    customer_id: Optional[CustomerId] = None
    order_id: Optional[Id] = None
    rating: int = Field(ge=1, le=5)
    category: Optional[str] = None
    text_consent: bool = False
    text: Optional[str] = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _text_requires_consent(self) -> "FeedbackEvent":
        if self.text and not self.text_consent:
            raise ValueError("feedback text supplied without text_consent; minimize or omit")
        return self


class ConsentEvent(EventBase):
    stream: Literal["consent"]
    customer_id: CustomerId
    purpose: ConsentPurpose
    channel: ConsentChannel
    status: ConsentStatus
    captured_at: UTCDateTime
    source: str
    withdrawn_at: Optional[UTCDateTime] = None


class ItemSalesDailyEvent(EventBase):
    """Aggregated daily sales of one menu item at one outlet (no order or customer identity).

    Use when only an item-level export exists. `business_date` is the outlet-local trading date. A later event for the
    same (outlet, date, item) supersedes earlier ones (corrections).
    """

    stream: Literal["item_sales_daily"]
    outlet_id: Id
    business_date: date
    item_id: Id
    category_id: Id
    quantity: float = Field(gt=0)
    unit_price: float = Field(ge=0)
    net_amount: Optional[float] = Field(default=None, ge=0)   # defaults to quantity * unit_price


class RecommendationEventType(str, Enum):
    shown = "shown"
    selected = "selected"
    accepted = "accepted"


class RecommendationEvent(EventBase):
    """Impression/selection feedback supplied by the platform (needed for the recommendation-acceptance KPI)."""
    stream: Literal["recommendation"]
    recommendation_id: Id
    customer_id: CustomerId
    kind: Literal["reward", "item", "category"]
    target_id: Id
    event_type: RecommendationEventType
    outlet_id: Optional[Id] = None
    model_version: Optional[str] = None


Event = Annotated[
    Union[
        OutletEvent,
        CustomerEvent,
        MenuItemEvent,
        OrderEvent,
        LoyaltyEvent,
        RewardEvent,
        CampaignEvent,
        FeedbackEvent,
        ConsentEvent,
        RecommendationEvent,
        ItemSalesDailyEvent,
    ],
    Field(discriminator="stream"),
]
EVENT_ADAPTER: TypeAdapter = TypeAdapter(Event)
