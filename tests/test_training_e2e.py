"""End to end: ingest -> train_all -> model cards -> staged artifacts -> approval-gated release -> served calibrated scores."""
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.evaluation.synthetic import DEFAULT_END
from src.models.registry import ModelRegistry
from src.models.training import train_all
from tests.conftest import AUTH, TENANT, base, make_settings


@pytest.fixture(scope="module")
def trained(store, tmp_path_factory):
    s = make_settings()
    reg = ModelRegistry(tmp_path_factory.mktemp("artifacts"))
    rep = train_all(store, s, reg, TENANT, DEFAULT_END)
    return s, reg, rep


def _step(rep, name):
    return next(x for x in rep["steps"] if x["step"] == name)


def test_training_report_steps(trained):
    _, reg, rep = trained
    names = [x["step"] for x in rep["steps"]]
    assert names[:3] == ["data_quality", "leakage_check", "churn_h30"]
    assert _step(rep, "leakage_check")["status"] == "ok"
    churn = _step(rep, "churn_h30")
    assert churn["status"] == "trained" and churn["detail"]["stage"] == "staging"
    assert churn["detail"]["shadow"]["passes"] is True
    assert "fairness_flags" in churn["detail"] and "psi" in churn["detail"]["stability"]


def test_artifacts_have_model_cards_and_start_in_staging(trained):
    _, reg, rep = trained
    versions = reg.list_models(TENANT)[TENANT]["churn_h30"]["versions"]
    (ver, meta), = versions.items()
    assert meta["stage"] == "staging" and meta["sha256"] and meta["approved_by"] is None
    card = (reg.root / meta["path"] / "MODEL_CARD.md").read_text()
    for needle in ("Intended use", "Out of scope", "Known limitations", "Subgroup performance", "advisory"):
        assert needle in card
    assert reg.serving(TENANT, "churn_h30") == (None, None)         # nothing serves until approved


def test_release_then_serve_calibrated_scores(trained, store):
    s, reg, rep = trained
    ver = next(iter(reg.list_models(TENANT)[TENANT]["churn_h30"]["versions"]))
    with pytest.raises(PermissionError):
        reg.promote(TENANT, "churn_h30", ver, "production")          # no approver
    reg.promote(TENANT, "churn_h30", ver, "shadow")
    reg.promote(TENANT, "churn_h30", ver, "production", approved_by="ml-lead@kharchify")
    c = TestClient(create_app(s, store, reg, now_fn=lambda: DEFAULT_END + timedelta(hours=2)))
    ids = [f"cust_{i:05d}" for i in range(60)]
    j = c.post("/v1/churn/score", headers=AUTH, json=base(customer_ids=ids + ["ghost"])).json()
    ok = [r for r in j["results"] if r["status"] == "ok"]
    assert ok and all(r["prediction"]["calibrated"] and 0 <= r["prediction"]["risk_probability"] <= 1 and
                      r["prediction"]["model_version"] == ver for r in ok)
    assert all(r["prediction"]["reason_codes"] for r in ok[:20])
    assert [r for r in j["results"] if r["customer_id"] == "ghost"][0]["status"] == "insufficient_data"
    lows = [r for r in ok if r["prediction"]["risk_band"] == "low"]
    highs = [r for r in ok if r["prediction"]["risk_band"] == "high"]
    if lows and highs:
        assert max(r["prediction"]["risk_probability"] for r in lows) < min(r["prediction"]["risk_probability"] for r in highs)
    # rollback leaves the service on the explicit uncalibrated baseline rather than failing
    reg.rollback(TENANT, "churn_h30")
    j2 = c.post("/v1/churn/score", headers=AUTH, json=base(customer_ids=ids[:5])).json()
    assert all(r["prediction"]["calibrated"] is False for r in j2["results"] if r["status"] == "ok")


def test_training_declines_when_data_is_too_thin(tmp_path):
    from src.evaluation.synthetic import build_store, generate_tenant_events
    s = make_settings()
    ev = generate_tenant_events("t_small", n_customers=8, days=40, seed=1, campaign=False)
    st, _, _ = build_store(ev, s)
    rep = train_all(st, s, ModelRegistry(tmp_path), "t_small", DEFAULT_END)
    assert rep["steps"][-1]["status"] == "insufficient_data" and len(rep["steps"]) == 2
