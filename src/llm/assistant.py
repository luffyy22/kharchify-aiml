"""Natural-language insights over allow-listed analytics (spec 5.6)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

from src.common.config import Settings

from .guard import GuardError, grounding_check, scrub_output, validate_request
from .planner import KeywordPlanner, ToolCall, build_clients
from .tools import AnalyticsTools, MetricResult

SUPPORTED_HELP = ("I can answer questions about visit trends by segment, campaign incremental repeat rate, "
                  "recommended rewards by segment, and customer counts by segment.")


@dataclass
class InsightAnswer:
    status: str
    answer: str
    metric_sources: list[dict] = field(default_factory=list)
    definitions: list[str] = field(default_factory=list)
    period: Optional[dict] = None
    outlet_scope: Optional[str] = None
    comparison_baseline: Optional[str] = None
    sample_size: Optional[int] = None
    caveats: list[str] = field(default_factory=list)
    refusal_code: Optional[str] = None
    grounded: bool = True


class InsightsAssistant:
    def __init__(self, settings: Settings, store, features, metrics=None,
                 now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.settings, self.store, self.metrics, self.now_fn = settings, store, metrics, now_fn
        self.tools = AnalyticsTools(settings, store, features, now_fn)
        self.planner, self.composer = build_clients(settings)

    def answer(self, tenant_id: str, user_role: str, outlet_scope: list[str] | None, question: str,
               start: datetime, end: datetime) -> InsightAnswer:
        try:
            q = validate_request(question, user_role, self.settings.llm, tenant_id, outlet_scope,
                                 set(self.store.outlets(tenant_id)), start, end, self.now_fn())
        except GuardError as e:
            return InsightAnswer(e.status, e.message, refusal_code=e.code)
        try:
            calls = self.planner.plan(q)
        except Exception:  # noqa: BLE001 - never fail open; fall back to the deterministic planner
            calls = KeywordPlanner().plan(q)
        calls = [c for c in calls if c.name in __import__("src.llm.tools", fromlist=["TOOL_SPECS"]).TOOL_SPECS]
        calls = calls[: self.settings.llm.max_tool_calls]
        if not calls:
            return InsightAnswer("unsupported_request", f"I can't answer that from the approved analytics. {SUPPORTED_HELP}",
                                 refusal_code="NO_MATCHING_TOOL")
        results: list[MetricResult] = []
        for c in calls:
            params = _clean(c)
            try:
                results.append(self.tools.call(c.name, tenant_id, outlet_scope, start, end, **params))
            except Exception:  # noqa: BLE001
                return InsightAnswer("model_unavailable", "The analytics function failed; try again later.",
                                     refusal_code="TOOL_ERROR")
        ok = [r for r in results if r.status == "ok"]
        meta = dict(metric_sources=[{"tool": r.tool, "data_freshness": r.data_freshness, "status": r.status} for r in results],
                    definitions=[r.definition for r in results], period={"start": start.isoformat(), "end": end.isoformat()},
                    outlet_scope=results[0].outlet_scope, comparison_baseline=results[0].comparison_baseline,
                    sample_size=sum(r.sample_size for r in results),
                    caveats=sorted({c for r in results for c in r.caveats}))
        if not ok:
            return InsightAnswer("insufficient_data", "I do not have enough data to answer this reliably. "
                                 + " ".join(meta["caveats"][:2]), **meta)
        text, grounded = self._compose(q, ok, tenant_id)
        return InsightAnswer("ok", scrub_output(text), grounded=grounded, **meta)

    def _compose(self, question: str, results: list[MetricResult], tenant_id: str) -> tuple[str, bool]:
        det = " ".join(_describe(r) for r in results)
        if self.composer is None:
            return det, True
        try:
            payload = json.dumps([{"tool": r.tool, "values": r.values, "sample_size": r.sample_size,
                                   "baseline": r.comparison_baseline} for r in results], default=str)
            text, (tin, tout) = self.composer.compose(question, payload)
            if self.metrics:
                self.metrics.record_llm_usage(tin, tout, (tin * 3 + tout * 15) / 1e6, tenant_id)  # rough, configurable cost
            nums = [n for r in results for n in r.numbers()]
            period_tokens = {str(r.period[k])[:4] for r in results for k in r.period} | {"2024", "2025", "2026", "2027"}
            if grounding_check(text, nums, period_tokens):
                return text, True
            if self.metrics:
                self.metrics.inc("llm_grounding_failures_total")
        except Exception:  # noqa: BLE001
            if self.metrics:
                self.metrics.inc("llm_errors_total")
        return det, True


def _clean(c: ToolCall) -> dict:
    allowed = {"recommended_reward_for_segment": {"segment", "high_value_only"}}.get(c.name, set())
    p = {k: v for k, v in c.params.items() if k in allowed}
    if "segment" in p:
        from src.common.types import SEGMENTS
        if p["segment"] not in SEGMENTS:
            p.pop("segment")
    if "high_value_only" in p:
        p["high_value_only"] = bool(p["high_value_only"])
    return p


def _describe(r: MetricResult) -> str:
    v = r.values
    if r.tool == "segment_visit_trends":
        worst = [x for x in v if x["change"] < 0][:2]
        if not worst:
            return (f"No segment visited less often than in the previous period (based on {r.sample_size} customers).")
        parts = [f"{x['segment']} ({x['visits_per_customer_previous']} to {x['visits_per_customer_current']} visits per customer, "
                 f"{x['customers']} customers)" for x in worst]
        return ("Visits per customer fell most in: " + "; ".join(parts) + f". Compared with the {r.comparison_baseline}.")
    if r.tool == "campaign_incremental_repeat_rate":
        t = v[0]
        return (f"Campaign {t['campaign_id']} had the highest incremental repeat rate: {t['incremental_repeat_rate_pct_points']} "
                f"percentage points (95% interval {t['ci_low_pct_points']} to {t['ci_high_pct_points']}), "
                f"{t['treatment_customers']} treated vs {t['control_customers']} control customers.")
    if r.tool == "recommended_reward_for_segment":
        t = v[0]
        return (f"The reward ranked highest for this segment is {t['reward_id']} (mean ranking score {t['mean_rank_score']}, "
                f"top choice for {t['top_choice_share_pct']}% of {r.sample_size} customers). This is a ranking, not a measured effect.")
    if r.tool == "top_selling_items":
        parts = [f"{x['item']} ({x['units']} units, {x['share_of_units_pct']}% of units)" for x in v[:3]]
        return f"The best-selling items were: {'; '.join(parts)}. Based on {r.sample_size} units sold in the period."
    if r.tool == "category_revenue_mix":
        parts = [f"{x['category']} {x['revenue_share_pct']}% of revenue ({x['units']} units)" for x in v[:3]]
        return f"Revenue by category, largest first: {'; '.join(parts)}. Based on {r.sample_size} units sold in the period."
    if r.tool == "weekday_demand":
        top, low = v[0], v[-1]
        return (f"The busiest weekday was {top['weekday']} with {top['avg_units']} units per day on average "
                f"({top['days_observed']} days observed); the quietest was {low['weekday']} with {low['avg_units']} "
                f"({low['days_observed']} days observed).")
    if r.tool == "segment_distribution":
        return "Customers by segment: " + ", ".join(f"{x['segment']} {x['customers']}" for x in v) + "."
    return ""
