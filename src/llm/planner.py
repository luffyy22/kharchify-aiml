"""Tool planners. The default is deterministic (no external calls). An optional Anthropic adapter lets an LLM
choose among the SAME allow-listed tools and phrase the answer; its output is grounding-checked."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Optional, Protocol

from .tools import SEGMENT_KEYWORDS, TOOL_SPECS


@dataclass
class ToolCall:
    name: str
    params: dict = field(default_factory=dict)


class Planner(Protocol):
    def plan(self, question: str) -> list[ToolCall]: ...


class KeywordPlanner:
    def plan(self, question: str) -> list[ToolCall]:
        q = question.lower()
        calls: list[ToolCall] = []
        if re.search(r"(reduc|fewer|declin|drop|fell|fall|down).{0,40}visit|visit.{0,40}(reduc|fewer|declin|drop|fell|fall|down)", q) \
                or ("segment" in q and "visit" in q):
            calls.append(ToolCall("segment_visit_trends"))
        if re.search(r"campaign.{0,40}(incremental|repeat|perform|work|best)|(incremental|repeat).{0,40}campaign|best campaign", q):
            calls.append(ToolCall("campaign_incremental_repeat_rate"))
        if re.search(r"(reward|offer|incentive).{0,60}(recommend|best|suggest|work)|(recommend|suggest).{0,40}(reward|offer)", q):
            seg = None
            for kw, label in sorted(SEGMENT_KEYWORDS.items(), key=lambda x: -len(x[0])):
                if kw in q:
                    seg = label
                    break
            if "lapsed" in q and ("high value" in q or "high-value" in q or "vip" in q):
                calls.append(ToolCall("recommended_reward_for_segment", {"segment": "Lapsed", "high_value_only": True}))
            elif seg:
                calls.append(ToolCall("recommended_reward_for_segment", {"segment": seg, "high_value_only": False}))
        if re.search(r"(best|top|most)[- ](selling|sold|popular|ordered)|best[- ]?sellers?|(selling|popular) (dish|item|food)s?|which (dish|item)s? (sell|sold)", q):
            calls.append(ToolCall("top_selling_items"))
        if re.search(r"which categor|categor(y|ies).{0,40}(revenue|sales|earn|mix|sell|perform)|(revenue|sales).{0,20}by categor", q):
            calls.append(ToolCall("category_revenue_mix"))
        if re.search(r"busiest|quietest|slowest day|which (week)?day|day of (the )?week|weekday|weekend", q):
            calls.append(ToolCall("weekday_demand"))
        if re.search(r"how many customers|customers? (by|per) segment|segment (breakdown|distribution|mix)", q):
            calls.append(ToolCall("segment_distribution"))
        return calls


class AnthropicClient:
    """Optional adapter (pip install kharchify-ai-ml[llm]; ANTHROPIC_API_KEY). Not exercised by the test-suite."""

    def __init__(self, model: str) -> None:
        import anthropic  # lazy import
        self.client = anthropic.Anthropic()
        self.model = model

    def plan(self, question: str) -> list[ToolCall]:
        tools = [{"name": n, "description": s["description"],
                  "input_schema": {"type": "object", "properties": (
                      {"segment": {"type": "string"}, "high_value_only": {"type": "boolean"}}
                      if n == "recommended_reward_for_segment" else {}), "additionalProperties": False}}
                 for n, s in TOOL_SPECS.items()]
        r = self.client.messages.create(
            model=self.model, max_tokens=300, tools=tools, tool_choice={"type": "any"},
            system="Choose analytics functions that answer the restaurant owner's question. Never invent functions.",
            messages=[{"role": "user", "content": question}])
        self.last_usage = (r.usage.input_tokens, r.usage.output_tokens)
        return [ToolCall(b.name, dict(b.input)) for b in r.content if b.type == "tool_use" and b.name in TOOL_SPECS]

    def compose(self, question: str, results_json: str) -> tuple[str, tuple[int, int]]:
        r = self.client.messages.create(
            model=self.model, max_tokens=500,
            system=("Answer in 2-4 sentences using ONLY the numbers in the provided results. Mention the period, "
                    "comparison baseline and sample size. Do not add numbers, names or advice beyond the data."),
            messages=[{"role": "user", "content": f"Question: {question}\nResults: {results_json}"}])
        text = "".join(b.text for b in r.content if b.type == "text")
        return text, (r.usage.input_tokens, r.usage.output_tokens)


def build_clients(settings) -> tuple[Planner, Optional[AnthropicClient]]:
    if settings.llm.enabled and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            c = AnthropicClient(settings.llm.model)
            return c, c  # type: ignore[return-value]
        except Exception:  # noqa: BLE001
            pass
    return KeywordPlanner(), None
