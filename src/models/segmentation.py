"""RFM + lifecycle segmentation: transparent, configurable deterministic rules (spec 5.1)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from src.common.config import SegmentConfig
from src.common.types import LIFECYCLE_STAGE, UNKNOWN_SEGMENT, segment_id

MODEL_VERSION = "segments_rules_1.0.0"


@dataclass
class SegmentResult:
    customer_id: str
    segment_id: str
    segment_label: str
    lifecycle_stage: str
    reason_codes: list[str]
    quality_flag: str  # ok | insufficient_history
    confidence: str    # low | medium | high (from history depth)
    rfm: dict
    effective_at: datetime
    feature_window: str
    model_version: str = MODEL_VERSION


def _quintile(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    if series.nunique() < 2:
        return pd.Series(3, index=series.index)
    r = series.rank(method="average", pct=True)
    score = np.ceil(r * 5).clip(1, 5)
    return score if higher_is_better else 6 - score


def segment_customers(features: pd.DataFrame, cfg: SegmentConfig, as_of: datetime,
                      feature_window: str = "180d") -> dict[str, SegmentResult]:
    out: dict[str, SegmentResult] = {}
    if features.empty:
        return out
    active_spend = features.loc[features["completed_orders_180d"] >= 1, "net_spend_180d"]
    # a "top spend tier" is meaningless when spend is identical for everyone
    vip_cut = active_spend.quantile(cfg.vip_spend_percentile) if active_spend.nunique() >= 2 else np.inf
    r_score = _quintile(features["days_since_last_completed_order"], higher_is_better=False)
    f_score = _quintile(features["completed_orders_90d"])
    m_score = _quintile(features["net_spend_90d"])
    for cid, row in features.iterrows():
        label, reasons, quality = _classify(row, cfg, vip_cut)
        out[str(cid)] = SegmentResult(
            customer_id=str(cid),
            segment_id=segment_id(label),
            segment_label=label,
            lifecycle_stage=LIFECYCLE_STAGE[label],
            reason_codes=reasons,
            quality_flag=quality,
            confidence=_conf(row, quality),
            rfm={
                "recency_days": round(float(row["days_since_last_completed_order"]), 2),
                "frequency_90d": int(row["completed_orders_90d"]),
                "monetary_90d": round(float(row["net_spend_90d"]), 2),
                "r_score": int(r_score[cid]), "f_score": int(f_score[cid]), "m_score": int(m_score[cid]),
            },
            effective_at=as_of,
            feature_window=feature_window,
        )
    return out


def _conf(row, quality: str) -> str:
    if quality != "ok":
        return "low"
    n = row["n_orders_total"]
    return "high" if n >= 6 else "medium" if n >= 3 else "low"


def unknown_result(customer_id: str, as_of: datetime) -> SegmentResult:
    return SegmentResult(customer_id, segment_id(UNKNOWN_SEGMENT), UNKNOWN_SEGMENT, LIFECYCLE_STAGE[UNKNOWN_SEGMENT],
                         ["NO_COMPLETED_ORDERS"], "insufficient_history", "low",
                         {"recency_days": None, "frequency_90d": 0, "monetary_90d": 0.0,
                          "r_score": None, "f_score": None, "m_score": None}, as_of, "180d")


def _classify(row: pd.Series, c: SegmentConfig, vip_cut: float) -> tuple[str, list[str], str]:
    n = row["n_orders_total"]
    rec = row["days_since_last_completed_order"]
    if n < 1:
        return UNKNOWN_SEGMENT, ["NO_COMPLETED_ORDERS"], "insufficient_history"
    insufficient = n < c.min_orders_for_segmentation
    q = "insufficient_history" if insufficient else "ok"
    # New: recent first order (never forced into a behavioural segment on thin history)
    if row["tenure_days"] <= c.new_customer_days and n <= 2:
        return "New", ["FIRST_ORDER_RECENT"] + (["INSUFFICIENT_HISTORY"] if insufficient else []), q
    if insufficient:
        # old customer with one order: do not infer behaviour; New/Unknown with data-quality reason
        if rec >= c.lapsed_days:
            return "Lapsed", ["RECENCY_BEYOND_LAPSE_THRESHOLD", "INSUFFICIENT_HISTORY"], q
        return "New", ["INSUFFICIENT_HISTORY"], q
    prev_gap = row["prev_gap_days"]
    if pd.notna(prev_gap) and prev_gap >= c.recovered_prior_gap_days and rec <= c.recovered_window_days:
        return "Recovered", ["RETURNED_AFTER_LONG_GAP"], q
    if rec >= c.lapsed_days:
        return "Lapsed", ["RECENCY_BEYOND_LAPSE_THRESHOLD"], q
    gap_mean = row["visit_gap_mean"]
    adaptive = max(c.at_risk_min_days, c.at_risk_gap_multiplier * gap_mean) if (n >= 3 and pd.notna(gap_mean)) \
        else c.at_risk_days
    if rec >= adaptive:
        return "At Risk", ["RECENCY_BEYOND_AT_RISK_THRESHOLD"], q
    if row["net_spend_180d"] >= vip_cut and row["completed_orders_180d"] >= c.vip_min_orders_180d:
        return "High Value/VIP", ["TOP_SPEND_AND_FREQUENT"], q
    if row["discount_share"] >= c.discount_sensitive_share and n >= c.discount_sensitive_min_orders:
        return "Discount Sensitive", ["HIGH_DISCOUNT_SHARE"], q
    if row["completed_orders_90d"] >= c.active_regular_orders_90d:
        return "Active Regular", ["FREQUENT_RECENT_ORDERS"], q
    return "Promising", ["RECENT_BUT_INFREQUENT"], q
