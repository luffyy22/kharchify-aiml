"""Advisory mirrors of platform eligibility rules. The platform ALWAYS re-validates at execution time."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field


class RewardCandidate(BaseModel):
    reward_id: str
    reward_type: str
    cost_estimate: float = Field(ge=0)
    value_estimate: Optional[float] = Field(default=None, ge=0)
    active: bool = True
    active_from: Optional[datetime] = None
    active_to: Optional[datetime] = None
    eligible_outlets: list[str] = []           # empty => all outlets
    eligible_item_ids: list[str] = []
    eligible_category_ids: list[str] = []
    budget_remaining: Optional[float] = None   # campaign/reward budget supplied by the platform
    max_cost_per_customer: Optional[float] = None
    constraints: dict = {}


def filter_candidates(cands: list[RewardCandidate], outlet_id: str, as_of: datetime,
                      customer_budget: float | None = None) -> tuple[list[RewardCandidate], list[dict]]:
    keep, dropped = [], []
    for c in cands:
        reason = None
        if not c.active:
            reason = "INACTIVE"
        elif c.active_from and _naive(c.active_from) > _naive(as_of):
            reason = "NOT_YET_ACTIVE"
        elif c.active_to and _naive(c.active_to) < _naive(as_of):
            reason = "EXPIRED"
        elif c.eligible_outlets and outlet_id not in c.eligible_outlets:
            reason = "OUT_OF_OUTLET_SCOPE"
        elif c.budget_remaining is not None and c.cost_estimate > c.budget_remaining:
            reason = "OVER_BUDGET"
        elif c.max_cost_per_customer is not None and c.cost_estimate > c.max_cost_per_customer:
            reason = "EXCEEDS_PER_CUSTOMER_COST_CAP"
        elif customer_budget is not None and c.cost_estimate > customer_budget:
            reason = "EXCEEDS_PER_CUSTOMER_COST_CAP"
        if reason:
            dropped.append({"reward_id": c.reward_id, "excluded_reason": reason})
        else:
            keep.append(c)
    return keep, dropped


def _naive(dt: datetime) -> datetime:
    return dt if dt.tzinfo is None else dt.astimezone(timezone.utc).replace(tzinfo=None)
