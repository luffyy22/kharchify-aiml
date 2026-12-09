from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.common.config import Settings
from src.common.types import InsufficientDataError
from src.evaluation.metrics import expected_calibration_error
from src.evaluation.synthetic import DEFAULT_END, generate_tenant_events
from src.features.compute import build_snapshot
from src.models.affinity import AffinityModel
from src.models.churn import ChurnModel, score_churn, time_split, train_churn
from src.models.segmentation import segment_customers
from src.ranking.filters import RewardCandidate
from src.ranking.rewards import RewardHistory, rank_rewards
from tests.conftest import TENANT, make_settings

AS_OF = DEFAULT_END


def _row(**kw):
    base = dict(n_orders_total=6, days_since_last_completed_order=10, tenure_days=200, completed_orders_30d=2,
                completed_orders_90d=4, completed_orders_180d=6, net_spend_30d=500, net_spend_90d=1500,
                net_spend_180d=3000, average_order_value=400, visit_gap_mean=20, visit_gap_std=5, prev_gap_days=20,
                unique_categories=3, category_entropy=1.0, discount_share=0.1, refund_rate=0, order_frequency_trend=0,
                spend_trend=0, visit_interval_deviation=0, delivery_share=0, campaigns_received_90d=0,
                campaign_redemptions_90d=0, reward_redemptions_180d=0, loyalty_events_180d=0)
    base.update(kw)
    return base


def _seg(rows, ids=None):
    df = pd.DataFrame(rows, index=ids or [f"c{i}" for i in range(len(rows))]).astype(float)
    return segment_customers(df, Settings.load().segments, AS_OF)


# ------------------------------------------------------------------ segmentation
def test_segmentation_rules():
    out = _seg([
        _row(n_orders_total=0),                                                         # c0 unknown
        _row(n_orders_total=1, tenure_days=5, days_since_last_completed_order=5),        # c1 new, thin history
        _row(days_since_last_completed_order=150),                                       # c2 lapsed
        _row(days_since_last_completed_order=70),                                        # c3 at risk
        _row(prev_gap_days=140, days_since_last_completed_order=10),                     # c4 recovered
        _row(discount_share=0.6),                                                        # c5 discount sensitive
        _row(completed_orders_90d=5),                                                    # c6 active regular
        _row(n_orders_total=1, tenure_days=300, days_since_last_completed_order=200),    # c7 thin history, old
    ])
    got = {k: v.segment_label for k, v in out.items()}
    assert got["c0"] == "Unknown" and out["c0"].quality_flag == "insufficient_history"
    assert got["c1"] == "New" and out["c1"].quality_flag == "insufficient_history"
    assert got["c2"] == "Lapsed" and got["c3"] == "At Risk" and got["c4"] == "Recovered"
    assert got["c5"] == "Discount Sensitive" and got["c6"] == "Active Regular"
    assert "INSUFFICIENT_HISTORY" in out["c7"].reason_codes     # not forced into a behavioural segment silently
    assert all(v.reason_codes and v.lifecycle_stage for v in out.values())


def test_vip_requires_top_spend_and_frequency():
    rows = [_row(net_spend_180d=100 + i * 10) for i in range(10)] + [_row(net_spend_180d=5000, completed_orders_180d=6)]
    out = _seg(rows)
    assert out["c10"].segment_label == "High Value/VIP"
    assert out["c0"].segment_label != "High Value/VIP"


def test_segments_on_real_snapshot_cover_everyone(store, settings):
    f = build_snapshot(store, settings, TENANT, AS_OF).frame
    segs = segment_customers(f, settings.segments, AS_OF)
    assert set(segs) == set(f.index)
    assert len({s.segment_label for s in segs.values()}) >= 5


# ------------------------------------------------------------------ churn
def test_churn_gate_raises_insufficient_data():
    s = Settings.load()  # production gates: 500 rows / 50+50
    small = generate_tenant_events("t", n_customers=25, days=200, seed=3, campaign=False)
    from src.evaluation.synthetic import build_store
    st, _, _ = build_store(small, s)
    with pytest.raises(InsufficientDataError):
        train_churn(st, s, "t", AS_OF, 30)


@pytest.fixture(scope="module")
def churn_trained(store, settings):
    return train_churn(store, settings, TENANT, AS_OF, 30)


def test_churn_training_report_is_honest(churn_trained):
    model, rep, test = churn_trained
    assert rep["selected"] in ("baseline_rule", "hgb")
    assert rep["baseline_test"]["roc_auc"] > 0.55          # the signal in the synthetic data is real
    assert model.data_window["train_rows"] > 0 and model.data_window["test_rows"] > 0
    assert rep["gate"]["rows"] >= 300
    assert abs((rep["chosen_test"]["roc_auc"] or 0) - (rep["baseline_test"]["roc_auc"] if rep["selected"] == "baseline_rule"
                                                         else rep["classifier_test"]["roc_auc"])) < 1e-9


def test_churn_probabilities_are_calibrated(churn_trained):
    model, rep, test = churn_trained
    assert expected_calibration_error(test["label"], test["p"]) < 0.12
    assert test["p"].between(0, 1).all()


def test_churn_split_is_chronological_with_embargo(store, settings):
    from src.models.churn import make_labeled_dataset, observation_dates
    dates = observation_dates(store, settings, TENANT, AS_OF, 30)
    ds = make_labeled_dataset(store, settings, TENANT, dates, 30)
    tr, va, te = time_split(ds, 30)
    assert ds.loc[tr, "obs_date"].max() < ds.loc[va, "obs_date"].min() < ds.loc[va, "obs_date"].max() < ds.loc[te, "obs_date"].min()
    assert (ds.loc[va, "obs_date"].min() - ds.loc[tr, "obs_date"].max()).days >= 30
    assert (ds.loc[te, "obs_date"].min() - ds.loc[va, "obs_date"].max()).days >= 30
    assert (ds["label_window_end"] - ds["obs_date"]).dt.days.eq(30).all()


def test_churn_serving_fallbacks(store, settings):
    f = build_snapshot(store, settings, TENANT, AS_OF).frame
    one = f[f["n_orders_total"] < 2].index[:1].tolist()
    many = f[f["n_orders_total"] >= 3].index[:3].tolist()
    res = score_churn(f, one + many + ["ghost"], 30, None, settings.churn)
    by = {r.customer_id: r for r in res}
    assert by["ghost"].status == "insufficient_data" and by["ghost"].risk_probability is None
    if one:
        assert by[one[0]].status == "insufficient_data"
    for c in many:
        assert by[c].status == "ok" and by[c].risk_probability is None and by[c].calibrated is False
        assert by[c].reason_codes[0] == "UNCALIBRATED_RULE_BASELINE"


def test_churn_with_model_returns_probability_and_reasons(store, settings, churn_trained):
    model, _, _ = churn_trained
    f = build_snapshot(store, settings, TENANT, AS_OF).frame
    ids = f[f["n_orders_total"] >= 4].index[:20].tolist()
    res = score_churn(f, ids, 30, model, settings.churn)
    assert all(r.status == "ok" and 0 <= r.risk_probability <= 1 and r.risk_band in ("low", "medium", "high") for r in res)
    assert all(r.calibrated for r in res)


# ------------------------------------------------------------------ affinity
def test_affinity_never_recommends_unavailable_items(store, settings):
    m = AffinityModel.fit(store, settings, TENANT, AS_OF)
    gone = sorted(m.item_cat)[0]
    m.available.discard(gone)
    r = m.recommend("cust_00002", "out_1", top_n=50)
    assert gone not in [i.item_id for i in r.items]
    r2 = m.recommend("cust_00002", "out_1", candidate_item_ids=[gone, sorted(m.item_cat)[1]])
    assert gone not in [i.item_id for i in r2.items]


def test_affinity_evidence_and_unknown_customer(store, settings):
    m = AffinityModel.fit(store, settings, TENANT, AS_OF)
    r = m.recommend("cust_00002", "out_1", top_n=5)
    assert r.status == "ok" and all(i.reason_codes for i in r.items[:3])
    assert [i.affinity_score for i in r.items] == sorted([i.affinity_score for i in r.items], reverse=True)
    u = m.recommend("ghost", "out_1", top_n=3)
    assert u.status == "insufficient_data" and u.items  # popularity fallback, clearly flagged


# ------------------------------------------------------------------ reward ranking
CANDS = [RewardCandidate(reward_id="a", reward_type="discount_percent", cost_estimate=40),
         RewardCandidate(reward_id="b", reward_type="free_item", cost_estimate=80),
         RewardCandidate(reward_id="expired", reward_type="cashback", cost_estimate=10, active_to=datetime(2020, 1, 1, tzinfo=timezone.utc)),
         RewardCandidate(reward_id="future", reward_type="cashback", cost_estimate=10, active_from=datetime(2099, 1, 1, tzinfo=timezone.utc)),
         RewardCandidate(reward_id="wrong_outlet", reward_type="cashback", cost_estimate=10, eligible_outlets=["out_9"]),
         RewardCandidate(reward_id="inactive", reward_type="cashback", cost_estimate=10, active=False),
         RewardCandidate(reward_id="pricey", reward_type="cashback", cost_estimate=900, max_cost_per_customer=100),
         RewardCandidate(reward_id="no_budget", reward_type="cashback", cost_estimate=50, budget_remaining=10)]


def test_reward_filters_and_ranking(store, settings):
    f = build_snapshot(store, settings, TENANT, AS_OF).frame
    cid = f[f["n_orders_total"] >= 4].index[0]
    r = rank_rewards(cid, "out_1", CANDS, AS_OF, settings, "At Risk", f.loc[cid], None, None, "retention")
    assert r.status == "ok"
    assert {x.reward_id for x in r.ranked} == {"a", "b"}
    reasons = {e["reward_id"]: e["excluded_reason"] for e in r.excluded}
    assert reasons == {"expired": "EXPIRED", "future": "NOT_YET_ACTIVE", "wrong_outlet": "OUT_OF_OUTLET_SCOPE",
                       "inactive": "INACTIVE", "pricey": "EXCEEDS_PER_CUSTOMER_COST_CAP", "no_budget": "OVER_BUDGET"}
    assert [x.rank for x in r.ranked] == [1, 2] and r.ranked[0].expected_incremental_lift is None
    assert any("not a calibrated probability" in c for c in r.caveats)


def test_reward_margin_objective_penalises_cost(store, settings):
    f = build_snapshot(store, settings, TENANT, AS_OF).frame
    cid = f[f["n_orders_total"] >= 4].index[0]
    cheap = RewardCandidate(reward_id="cheap", reward_type="discount_percent", cost_estimate=10)
    dear = RewardCandidate(reward_id="dear", reward_type="discount_percent", cost_estimate=500)
    r = rank_rewards(cid, "out_1", [dear, cheap], AS_OF, settings, "At Risk", f.loc[cid], None, None, "margin")
    assert r.ranked[0].reward_id == "cheap"


def test_reward_insufficient_for_unknown_customer(settings):
    r = rank_rewards("ghost", "out_1", CANDS, AS_OF, settings, None, None, None, None)
    assert r.status == "insufficient_data" and r.ranked == []


def test_offer_fatigue_flagged(store, settings):
    f = build_snapshot(store, settings, TENANT, AS_OF).frame
    cid = f[f["n_orders_total"] >= 4].index[0]
    h = RewardHistory(store, settings, TENANT, AS_OF, {})
    h.cust_exposed[(cid, "discount_percent")] = 5
    r = rank_rewards(cid, "out_1", CANDS[:1], AS_OF, settings, "At Risk", f.loc[cid], None, h)
    assert "OFFER_FATIGUE" in r.ranked[0].reason_codes
