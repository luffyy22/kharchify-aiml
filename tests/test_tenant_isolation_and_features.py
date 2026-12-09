from datetime import datetime, timedelta, timezone

import pytest

from src.common.config import Settings
from src.common.types import LeakageError
from src.evaluation.leakage import assert_no_future_features, assert_time_split_valid
from src.evaluation.synthetic import DEFAULT_END, generate_tenant_events
from src.features.compute import build_snapshot, snapshot_fingerprint
from src.ingestion.pipeline import Ingestor
from src.ingestion.store import EventStore
from tests.conftest import TENANT


def test_tenants_are_isolated():
    s = Settings.load()
    store = EventStore()
    ing = Ingestor(store, s, now_fn=lambda: DEFAULT_END + timedelta(days=1))
    a = generate_tenant_events("tenant_a", n_customers=60, days=200, seed=1, campaign=False)
    b = generate_tenant_events("tenant_b", n_customers=40, days=200, seed=2, campaign=False)
    ing.ingest(a + b, None, write_log=False)
    fa = build_snapshot(store, s, "tenant_a", DEFAULT_END).frame
    fb = build_snapshot(store, s, "tenant_b", DEFAULT_END).frame
    assert len(fa) > 0 and len(fb) > 0
    # both synthetic tenants reuse order ids ("ord_1"...): IDs must NOT collide or dedupe across tenants
    n_a = len({e["order_id"] for e in a if e["stream"] == "order"})
    n_b = len({e["order_id"] for e in b if e["stream"] == "order"})
    assert len(store.orders_df("tenant_a", completed_only=False)) == n_a
    assert len(store.orders_df("tenant_b", completed_only=False)) == n_b
    assert set(fa.index).isdisjoint(set()) and store.customers("tenant_a").keys() == {e["customer_id"] for e in a if e["stream"] == "customer"}
    assert store.orders_df("nobody").empty


def test_snapshot_has_no_future_information(store, settings):
    assert assert_no_future_features(store, settings, TENANT, DEFAULT_END - timedelta(days=90))


def test_snapshot_is_reproducible(store, settings):
    t = DEFAULT_END - timedelta(days=45)
    assert snapshot_fingerprint(build_snapshot(store, settings, TENANT, t)) == \
        snapshot_fingerprint(build_snapshot(store, settings, TENANT, t))


def test_time_split_validation():
    d = lambda n: [datetime(2026, 1, 1) + timedelta(days=x) for x in n]  # noqa: E731
    assert_time_split_valid(d([0, 7]), d([40, 47]), d([80, 87]), 30)
    with pytest.raises(LeakageError):
        assert_time_split_valid(d([0, 7]), d([14, 21]), d([80, 87]), 30)


def test_feature_sanity(store, settings):
    f = build_snapshot(store, settings, TENANT, DEFAULT_END).frame
    assert (f["days_since_last_completed_order"] >= 0).all()
    assert (f["net_spend_30d"] <= f["net_spend_90d"] + 1e-6).all()
    assert (f["completed_orders_30d"] <= f["completed_orders_180d"]).all()
    assert f["discount_share"].between(0, 1).all()


def test_outlet_scoping_changes_features(store, settings):
    all_ = build_snapshot(store, settings, TENANT, DEFAULT_END).frame
    o1 = build_snapshot(store, settings, TENANT, DEFAULT_END, "out_1").frame
    assert o1["n_orders_total"].sum() < all_["n_orders_total"].sum()
