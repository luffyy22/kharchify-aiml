from datetime import timedelta

import pytest

from src.common.types import InsufficientDataError
from src.common.config import Settings
from src.evaluation.synthetic import DEFAULT_END, build_store
from src.models.campaign import VALID, estimate_uplift, train_response_model, train_uplift_model, uplift_by_reward_type
from tests.conftest import TENANT, make_settings

CAMP = "camp_winback_1"
TC = DEFAULT_END - timedelta(days=100)


def _variant(events, fn, settings):
    ev = [e2 for e in events if (e2 := fn(dict(e))) is not None]
    store, _, _ = build_store(ev, settings)
    return store


def test_valid_randomized_campaign_estimates_uplift(store, settings):
    est = estimate_uplift(store, settings, TENANT, CAMP, DEFAULT_END)
    assert est.validity_status in VALID
    u = est.uplift_estimate["incremental_conversion"]
    assert u["ci_low"] < u["value"] < u["ci_high"] and u["value"] > 0     # the synthetic offer truly works
    assert est.sample_size["treatment"] >= 100 and est.sample_size["control"] >= 100
    assert est.funnel["assigned"] > est.funnel["sent"] >= est.funnel["delivered"] >= est.funnel["viewed"]
    assert "intent-to-treat" in est.uplift_estimate["analysis"]
    assert est.uplift_estimate["incremental_contribution_margin_per_customer"]["value"] is not None


def test_non_randomized_campaign_is_not_measured_causally(store, settings):
    est = estimate_uplift(store, settings, TENANT, "camp_vip_targeted", DEFAULT_END)
    assert est.validity_status == "invalid_no_control" and est.uplift_estimate is None
    assert est.descriptive and "not a causal" in est.descriptive["note"].lower()


def test_unknown_campaign(store, settings):
    est = estimate_uplift(store, settings, TENANT, "nope", DEFAULT_END)
    assert est.validity_status == "no_assignment_events" and est.uplift_estimate is None


def test_window_incomplete(store, settings):
    est = estimate_uplift(store, settings, TENANT, CAMP, TC + timedelta(days=5))
    assert est.validity_status == "window_incomplete" and est.uplift_estimate is None


def test_sample_ratio_mismatch(store, settings):
    est = estimate_uplift(store, settings, TENANT, CAMP, DEFAULT_END, expected_treatment_share=0.9)
    assert est.validity_status == "sample_ratio_mismatch"


def test_insufficient_sample(store):
    s = make_settings(campaigns={"min_arm_size": 100000})
    assert estimate_uplift(store, s, TENANT, CAMP, DEFAULT_END).validity_status == "insufficient_sample"


def test_not_randomized_flag(events, settings):
    def f(e):
        if e["stream"] == "campaign" and e["campaign_id"] == CAMP and e["event_type"] == "assigned":
            e["randomized"] = False
        return e
    st = _variant(events, f, settings)
    assert estimate_uplift(st, settings, TENANT, CAMP, DEFAULT_END).validity_status == "invalid_not_randomized"


def test_assignment_logged_after_send_is_invalid(events, settings):
    def f(e):
        if e["stream"] == "campaign" and e["campaign_id"] == CAMP and e["event_type"] == "assigned":
            # push assignment 3 hours AFTER the send; keep received_at consistent
            e["occurred_at"] = "2026-08-12T15:00:00Z"
            e["received_at"] = "2026-08-12T15:01:00Z"
        return e
    st = _variant(events, f, settings)
    assert estimate_uplift(st, settings, TENANT, CAMP, DEFAULT_END).validity_status == "invalid_assignment_after_send"


def test_contaminated_control_is_invalid(events, settings):
    ev = list(events)
    ctrl = next(e for e in events if e["stream"] == "campaign" and e["campaign_id"] == CAMP
                and e["event_type"] == "assigned" and e["arm"] == "control")
    ev.append({**ctrl, "event_id": "contam-1", "event_type": "sent", "occurred_at": "2026-08-12T13:00:00Z",
               "received_at": "2026-08-12T13:01:00Z"})
    st, _, _ = build_store(ev, settings)
    assert estimate_uplift(st, settings, TENANT, CAMP, DEFAULT_END).validity_status == "invalid_control_contaminated"


def test_no_control_group(events, settings):
    st = _variant(events, lambda e: None if (e["stream"] == "campaign" and e["campaign_id"] == CAMP and e.get("arm") == "control") else e, settings)
    assert estimate_uplift(st, settings, TENANT, CAMP, DEFAULT_END).validity_status == "invalid_no_control"


def test_uplift_by_reward_type_only_from_valid_designs(store, settings):
    m = uplift_by_reward_type(store, settings, TENANT, DEFAULT_END)
    assert set(m) == {"discount_percent"}          # rw_vip_bonus campaign is not randomized -> excluded


def test_response_and_uplift_models_are_gated(store):
    prod = Settings.load()
    with pytest.raises(InsufficientDataError):
        train_uplift_model(store, prod, TENANT, DEFAULT_END)
    with pytest.raises(InsufficientDataError):
        train_response_model(store, prod, TENANT, DEFAULT_END)


def test_response_and_uplift_models_train_when_gates_met(store, settings):
    m, rep = train_response_model(store, settings, TENANT, DEFAULT_END)
    assert rep["test"]["n"] > 0 and "selection_bias_note" in rep
    u, urep = train_uplift_model(store, settings, TENANT, DEFAULT_END)
    gap = urep["observed_uplift_top_third"] - urep["observed_uplift_bottom_third"]
    assert u.valid == (urep["qini_auc"] > 0 and gap >= settings.campaigns.uplift_min_top_bottom_gap)
