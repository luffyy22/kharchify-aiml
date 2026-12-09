from __future__ import annotations

import tempfile
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.common.config import Settings
from src.evaluation.synthetic import DEFAULT_END, build_store, generate_tenant_events
from src.ingestion.store import EventStore

TENANT = "tenant_demo"


def make_settings(**extra) -> Settings:
    over = {"churn": {"min_train_rows": 300, "min_positives": 30, "min_negatives": 30},
            "campaigns": {"min_arm_size": 100, "uplift_min_arm_size": 150, "min_exposed_for_propensity": 150,
                          "min_responders_for_propensity": 15}}
    over.update(extra)
    s = Settings.load(overrides=over)
    s.service_tokens = {"tok-demo": {"service": "core", "tenants": [TENANT]},
                        "tok-other": {"service": "core", "tenants": ["tenant_other"]},
                        "tok-ops": {"service": "ops", "tenants": ["*"]}}
    s.data_dir = ""
    s.artifact_dir = tempfile.mkdtemp()
    return s


@pytest.fixture(scope="session")
def settings():
    return make_settings()


@pytest.fixture(scope="session")
def events():
    return generate_tenant_events(TENANT, n_customers=900, seed=7)


@pytest.fixture(scope="session")
def built(settings, events):
    store, ing, rep = build_store(events, settings)
    return store, ing, rep


@pytest.fixture(scope="session")
def store(built):
    return built[0]


@pytest.fixture()
def client(settings, store):
    s = make_settings()
    app = create_app(s, store, now_fn=lambda: DEFAULT_END + timedelta(hours=2))
    return TestClient(app)


AUTH = {"Authorization": "Bearer tok-demo"}


def base(**kw):
    d = {"request_id": "req-1", "schema_version": "1.0", "tenant_id": TENANT}
    d.update(kw)
    return d


def valid_order(**kw):
    d = {"stream": "order", "event_id": "e-1", "schema_version": "1.0", "tenant_id": TENANT,
         "occurred_at": "2026-11-01T10:00:00Z", "received_at": "2026-11-01T10:01:00Z", "source_system": "pos",
         "order_id": "o-1", "outlet_id": "out_1", "customer_id": "cust_x1", "created_at": "2026-11-01T09:30:00Z",
         "completed_at": "2026-11-01T10:00:00Z", "status": "completed", "channel": "dine_in", "gross_amount": 500.0,
         "net_amount": 450.0, "discount": 50.0, "tax": 22.5, "refund_amount": 0.0,
         "lines": [{"line_id": "l1", "item_id": "item_x", "category_id": "mains", "quantity": 1, "net_line_amount": 450.0}]}
    d.update(kw)
    return d
