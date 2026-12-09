"""Shared enums, status codes, reason-code catalogue and exceptions."""
from __future__ import annotations

from enum import Enum


class Status(str, Enum):
    """Explicit response statuses required by the spec (section 8.2)."""

    ok = "ok"
    insufficient_data = "insufficient_data"
    stale_features = "stale_features"
    unsupported_request = "unsupported_request"
    model_unavailable = "model_unavailable"
    validation_error = "validation_error"


class Confidence(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class RiskBand(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class InsufficientDataError(Exception):
    """Raised when a data gate is not met. Callers must surface `insufficient_data`."""


class LeakageError(Exception):
    """Raised when a feature/label check detects future information."""


class ModelUnavailableError(Exception):
    pass


SEGMENTS = [
    "New",
    "Promising",
    "Active Regular",
    "High Value/VIP",
    "At Risk",
    "Lapsed",
    "Discount Sensitive",
    "Recovered",
]
UNKNOWN_SEGMENT = "Unknown"

LIFECYCLE_STAGE = {
    "Unknown": "unknown",
    "New": "onboarding",
    "Promising": "developing",
    "Active Regular": "established",
    "High Value/VIP": "established",
    "Discount Sensitive": "established",
    "At Risk": "declining",
    "Lapsed": "dormant",
    "Recovered": "reactivated",
}


def segment_id(label: str) -> str:
    return label.lower().replace("/", "_").replace(" ", "_")


# Stable machine-readable reason codes + human-readable text (spec 8.2: never free text only).
REASON_TEXT = {
    # churn drivers
    "VISIT_GAP_ABOVE_BASELINE": "Time since the last visit is longer than this customer's usual gap between visits.",
    "ORDER_FREQUENCY_DECLINING": "The customer is ordering less often than in the preceding period.",
    "SPEND_DECLINING": "Net spend has dropped compared with the preceding period.",
    "LONG_INACTIVITY": "No completed order for a long time relative to the restaurant's norm.",
    "DISCOUNT_DEPENDENT": "A large share of this customer's orders used a discount.",
    "LOW_REWARD_ENGAGEMENT": "The customer rarely engages with loyalty rewards.",
    "NO_RECENT_CAMPAIGN_RESPONSE": "Recent campaigns reached the customer without a measurable response.",
    "LIMITED_HISTORY": "Few completed orders are available for this customer.",
    "UNCALIBRATED_RULE_BASELINE": "No trained, calibrated model is active; a days-since-last-visit rule was used.",
    # segmentation
    "NO_COMPLETED_ORDERS": "No completed orders are on record for this customer.",
    "INSUFFICIENT_HISTORY": "Not enough history to place the customer in a behavioural segment.",
    "FIRST_ORDER_RECENT": "The customer's first order was recent.",
    "RETURNED_AFTER_LONG_GAP": "The customer returned after a long period of inactivity.",
    "RECENCY_BEYOND_LAPSE_THRESHOLD": "Last order is older than the lapse threshold.",
    "RECENCY_BEYOND_AT_RISK_THRESHOLD": "Last order is older than the at-risk threshold.",
    "TOP_SPEND_AND_FREQUENT": "Spend is in the top tier and visits are frequent.",
    "HIGH_DISCOUNT_SHARE": "A high share of orders used a discount.",
    "FREQUENT_RECENT_ORDERS": "Several orders in the last 90 days.",
    "RECENT_BUT_INFREQUENT": "Some recent activity, not yet a regular pattern.",
    # rewards
    "SEGMENT_FIT": "The reward type usually fits customers in this segment.",
    "HISTORICAL_RESPONSE_RATE": "Similar customers redeemed this kind of reward at a favourable rate.",
    "CATEGORY_PREFERENCE_MATCH": "The reward relates to categories the customer orders often.",
    "OFFER_FATIGUE": "The customer received similar offers repeatedly without redeeming.",
    "PRIOR_REDEMPTION": "The customer has redeemed this type of reward before.",
    "COST_EFFICIENT": "Estimated reward cost is low relative to the alternatives.",
    "HIGH_INCENTIVE_COST": "Estimated reward cost is high relative to the alternatives.",
    # products
    "PREVIOUSLY_ORDERED_CATEGORY": "The customer has ordered from this category before.",
    "OFTEN_ORDERED_TOGETHER": "Often ordered together with items the customer has ordered.",
    "POPULAR_AT_OUTLET": "Popular at this outlet.",
    "POPULAR_IN_DAYPART": "Popular at this outlet around the customer's usual time of day.",
    "SIMILAR_CUSTOMERS": "Customers with similar order history ordered this item.",
}

HIGH_LEVEL_CAVEAT_PROPENSITY = (
    "Response propensity is not incremental uplift: it does not show that the offer caused the visit."
)
