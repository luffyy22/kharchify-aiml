# Model card: natural-language loyalty insights

**Design:** the assistant can only call four allow-listed read-only analytics functions (`segment_visit_trends`, `campaign_incremental_repeat_rate`, `recommended_reward_for_segment`, `segment_distribution`) that return typed aggregates with definition, period, outlet scope, baseline, sample size and caveats. No SQL, no raw tables, no customer-level identifiers or contact details.
**Default planner/composer:** deterministic keyword planner and template answers (no external calls). Optional Anthropic adapter (`llm.enabled=true` + `ANTHROPIC_API_KEY`; model name in config) chooses among the **same** tools and phrases the answer; any answer containing a number that is not in the tool results is discarded in favour of the deterministic answer (grounding check). The adapter is **not exercised by the automated tests** against a live API.
**Guards:** role allow-list, question length, date-range sanity, outlet scope, refusal of prompt/internals requests, arbitrary SQL, PII requests and cross-tenant requests; PII redaction on input and output; minimum sample size → "I do not have enough data".
**Evaluation:** golden set `run_insight_eval` (tool selection, refusals, numeric grounding 100%).
**Limitations:** keyword planner covers a limited question set; unsupported questions are refused rather than guessed.
