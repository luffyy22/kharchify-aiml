"""Model-card rendering (docs/model_cards + per-artifact MODEL_CARD.md)."""
from __future__ import annotations

import json
from datetime import datetime, timezone


def _tbl(rows: list[tuple[str, object]]) -> str:
    return "\n".join(["| Field | Value |", "| --- | --- |"] + [f"| {k} | {v} |" for k, v in rows])


def render_model_card(name: str, version: str, tenant_id: str, intended_use: str, report: dict,
                      limitations: list[str], subgroup: dict | None = None, stability: dict | None = None,
                      extra: dict | None = None) -> str:
    out = [f"# Model card: {name} ({version})", "",
           _tbl([("Tenant (training cohort)", tenant_id), ("Generated", datetime.now(timezone.utc).isoformat()),
                 ("Status", "staging until shadow test + approval"), ("Authority", "advisory only: scores/recommendations")]),
           "", "## Intended use", intended_use, "", "## Out of scope",
           "- Awarding/deducting points, redeeming rewards, wallet changes, sending messages, applying discounts.",
           "- Individual-level decisions without platform business-rule, consent and budget checks.", "",
           "## Training data and gates", "```json", json.dumps(report.get("gate") or report.get("data_window") or {},
                                                                indent=2, default=str), "```", "",
           "## Evaluation", "```json", json.dumps({k: v for k, v in report.items() if k not in ("gate",)}, indent=2,
                                                  default=str)[:6000], "```", ""]
    if subgroup:
        out += ["## Subgroup performance and fairness flags", "```json", json.dumps(subgroup, indent=2, default=str)[:4000],
                "```", ""]
    if stability:
        out += ["## Stability", "```json", json.dumps(stability, indent=2, default=str), "```", ""]
    if extra:
        out += ["## Additional notes", "```json", json.dumps(extra, indent=2, default=str), "```", ""]
    out += ["## Known limitations"] + [f"- {x}" for x in limitations] + [""]
    return "\n".join(out)
