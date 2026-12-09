from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from src.common.config import Settings
from src.ingestion.contracts import EVENT_ADAPTER
from src.ingestion.pipeline import Ingestor
from src.ingestion.quality import data_quality_report
from src.ingestion.store import EventStore
from tests.conftest import TENANT, valid_order

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def _ing():
    store = EventStore()
    return store, Ingestor(store, Settings.load(), now_fn=lambda: NOW)


def test_valid_order_accepted():
    store, ing = _ing()
    r = ing.ingest([valid_order()], {TENANT})
    assert r.accepted == 1 and not r.rejected


@pytest.mark.parametrize("patch,needle", [
    ({"customer_id": "9876543210"}, "phone"),
    ({"phone": "9876543210"}, "phone"),
    ({"email": "a@b.com"}, "email"),
    ({"occurred_at": "2026-11-01T15:30:00+05:30", "received_at": "2026-11-01T10:01:00Z"}, "UTC"),
    ({"status": "completed", "completed_at": None}, "completed_at"),
    ({"refund_amount": 9999.0}, "refund"),
    ({"completed_at": "2026-11-01T08:00:00Z"}, "precedes"),
    ({"schema_version": "9.9"}, "schema_version"),
    ({"occurred_at": "2026-11-01T11:00:00Z", "received_at": "2026-11-01T10:00:00Z"}, "after received_at"),
    ({"occurred_at": "2027-06-01T00:00:00Z", "received_at": "2027-06-01T00:01:00Z"}, "future"),
])
def test_bad_events_rejected_with_reason(patch, needle):
    store, ing = _ing()
    r = ing.ingest([valid_order(**patch)], {TENANT})
    assert r.accepted == 0 and len(r.rejected) == 1
    assert needle.lower() in " ".join(r.rejected[0].errors).lower()


def test_duplicates_and_idempotency():
    store, ing = _ing()
    ing.ingest([valid_order()], {TENANT})
    r = ing.ingest([valid_order(), valid_order(event_id="e-2", idempotency_key="k1"),
                    valid_order(event_id="e-3", idempotency_key="k1")], {TENANT})
    assert r.duplicates == 2 and r.accepted == 1


def test_tenant_scope_enforced():
    store, ing = _ing()
    r = ing.ingest([valid_order(tenant_id="tenant_other")], {TENANT})
    assert r.accepted == 0 and r.rejected[0].errors == ["tenant_not_permitted"]
    assert not store.has_tenant("tenant_other")


def test_late_arrival_counted_and_point_in_time_reproducible():
    store, ing = _ing()
    ing.ingest([valid_order()], {TENANT})
    refund = valid_order(event_id="e-r", status="refunded", refund_amount=500.0,
                         occurred_at="2026-11-05T10:00:00Z", received_at="2026-11-09T10:00:00Z")
    r = ing.ingest([refund], {TENANT})
    assert r.late_arrivals == 1
    before = store.orders_df(TENANT, datetime(2026, 11, 3, tzinfo=timezone.utc))
    after = store.orders_df(TENANT, datetime(2026, 11, 10, tzinfo=timezone.utc), completed_only=False)
    assert before.iloc[0]["status"] == "completed"           # the later refund is invisible in the past
    assert after.iloc[0]["status"] == "refunded"


def test_feedback_text_never_stored():
    store, ing = _ing()
    fb = {"stream": "feedback", "event_id": "f1", "schema_version": "1.0", "tenant_id": TENANT,
          "occurred_at": "2026-11-01T10:00:00Z", "received_at": "2026-11-01T10:01:00Z", "source_system": "pos",
          "feedback_id": "fb1", "rating": 4, "text_consent": True, "text": "great biryani"}
    assert ing.ingest([fb], {TENANT}).accepted == 1
    assert store._tenants[TENANT].feedback[0].text is None
    fb2 = dict(fb, event_id="f2", feedback_id="fb2", text_consent=False)
    assert ing.ingest([fb2], {TENANT}).accepted == 0


def test_dead_letter_replay():
    store, ing = _ing()
    ing.ingest([valid_order(event_id="bad", customer_id="9876543210")], {TENANT})
    assert len(ing.dead_letters) == 1
    assert ing.replay_dead_letters().accepted == 0  # still invalid after replay; contract unchanged


def test_write_ahead_log_replay(tmp_path):
    store = EventStore()
    ing = Ingestor(store, Settings.load(), log_dir=tmp_path, now_fn=lambda: NOW)
    ing.ingest([valid_order()], {TENANT})
    store2 = EventStore()
    ing2 = Ingestor(store2, Settings.load(), log_dir=tmp_path, now_fn=lambda: NOW)
    assert ing2.replay_log_dir().accepted == 1
    assert len(store2.orders_df(TENANT)) == 1


def test_quality_report_and_gates(store):
    r = data_quality_report(store, TENANT, datetime(2026, 11, 20, tzinfo=timezone.utc))
    assert r.meets_descriptive_minimum and r.meets_predictive_target
    empty = data_quality_report(EventStore(), "nobody")
    assert "NO_DATA_FOR_TENANT" in empty.issues and not empty.meets_descriptive_minimum
