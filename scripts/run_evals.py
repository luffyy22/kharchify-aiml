"""Offline evaluation bundle: affinity vs popularity, response vs random/segment, reward replay + guardrails,
churn comparison (via training report), KPIs, insight-assistant suite. Prints JSON."""
import argparse
import json
from datetime import timedelta

from _common import load_store, parse_dt
from src.common.config import Settings
from src.evaluation.backtest import affinity_backtest, response_baselines, reward_guardrail_simulation, reward_replay
from src.evaluation.kpis import kpi_report
from src.evaluation.llm_eval import run_insight_eval
from src.features.store import FeatureService
from src.llm.assistant import InsightsAssistant

ap = argparse.ArgumentParser()
ap.add_argument("--events", required=True)
ap.add_argument("--tenant", required=True)
ap.add_argument("--as-of", default=None)
ap.add_argument("--campaign", default=None)
a = ap.parse_args()
s = Settings.load()
as_of = parse_dt(a.as_of)
st = load_store(a.events, s, as_of)
rep = {"affinity_backtest": affinity_backtest(st, s, a.tenant, as_of - timedelta(days=60)),
       "response_baselines": response_baselines(st, s, a.tenant, as_of),
       "reward_replay": reward_replay(st, s, a.tenant, as_of),
       "reward_guardrail_simulation": reward_guardrail_simulation(s),
       "kpis": kpi_report(st, s, a.tenant, as_of, a.campaign)}
rep["insight_eval"] = run_insight_eval(InsightsAssistant(s, st, FeatureService(st, s), now_fn=lambda: as_of + timedelta(hours=2)), a.tenant)
print(json.dumps(rep, indent=2, default=str))
