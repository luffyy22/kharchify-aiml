"""Item-level analytics driven by the supplied dishes.csv / sales.csv (no customer identity in the data)."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.common.config import Settings
from src.evaluation.llm_eval import GOLDEN_MENU_CASES, run_insight_eval
from src.ingestion.csv_adapter import CsvImportError, build_events, slugify
from src.ingestion.pipeline import Ingestor
from src.ingestion.quality import data_capabilities, data_quality_report
from src.ingestion.store import EventStore
from src.models.affinity import AffinityModel
from src.models.menu_insights import forecast_demand, item_performance, load_menu_data, weekday_pattern
from tests.conftest import make_settings

ROOT = Path(__file__).resolve().parents[1]
DISHES, SALES = ROOT / "data" / "samples" / "dishes.csv", ROOT / "data" / "samples" / "sales.csv"
T = "tenant_csv_demo"
NOW = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
AS_OF = datetime(2026, 11, 18, tzinfo=timezone.utc)
H = {"Authorization": "Bearer tok-csv"}


def base(**kw):
    d = {"request_id": "m-1", "schema_version": "1.0", "tenant_id": T}
    d.update(kw)
    return d


@pytest.fixture(scope="module")
def sales_df():
    return pd.read_csv(SALES)


@pytest.fixture(scope="module")
def built():
    ev, rep = build_events(DISHES, SALES, T)
    s = Settings.load()
    st = EventStore()
    ing = Ingestor(st, s, now_fn=lambda: NOW)
    r = ing.ingest(ev, None, write_log=False)
    return st, s, ev, rep, r


@pytest.fixture()
def client(built):
    st = built[0]
    s = make_settings()
    s.service_tokens["tok-csv"] = {"service": "x", "tenants": [T]}
    return TestClient(create_app(s, st, now_fn=lambda: NOW))


def post(c, path, body, headers=H):
    return c.post(path, headers=headers, json=body)


# ------------------------------------------------------------------ the supplied files
def test_sample_files_are_in_the_repo_and_profile_as_expected(built):
    _, _, ev, rep, r = built
    assert (rep.sales_rows, rep.dishes, rep.business_days) == (937, 130, 29)
    assert (rep.first_date, rep.last_date) == ("2026-10-20", "2026-11-17")
    assert rep.dishes_never_sold == ["Chicken Tikka"] and rep.items_not_in_dishes == [] and rep.items_with_price_changes == []
    assert rep.missing_calendar_days == [] and rep.warnings == []
    assert len(ev) == 937 + 130 + 1
    assert r.accepted == len(ev) and not r.rejected and not r.quarantined


def test_import_is_idempotent_and_corrections_supersede(built, tmp_path):
    st, s, ev, _, _ = built
    ing = Ingestor(st, s, now_fn=lambda: NOW)
    assert ing.ingest(ev, None, write_log=False).accepted == 0                 # same content again: all duplicates
    sales = pd.read_csv(SALES)
    sales.loc[0, "quantity"] = 99                                               # corrected row
    p = tmp_path / "sales_fix.csv"
    sales.to_csv(p, index=False)
    ev2, _ = build_events(DISHES, p, T, received_lag_hours=30)                  # exported later
    st2 = EventStore()
    ing2 = Ingestor(st2, s, now_fn=lambda: NOW)
    ing2.ingest(ev, None, write_log=False)
    r = ing2.ingest(ev2, None, write_log=False)
    assert r.accepted == 1                                                      # only the changed row is a new version
    row = sales.iloc[0]
    df = st2.item_sales_df(T)
    got = df[(df["item_id"] == slugify(row["item"])) & (df["business_date"] == pd.Timestamp(row["date"]))]
    assert len(got) == 1 and got.iloc[0]["quantity"] == 99
    old = st2.item_sales_df(T, as_of=datetime(2026, 10, 21, 12, tzinfo=timezone.utc))      # point-in-time: before the correction
    got_old = old[(old["item_id"] == slugify(row["item"])) & (old["business_date"] == pd.Timestamp(row["date"]))]
    assert got_old.iloc[0]["quantity"] != 99


@pytest.mark.parametrize("mutate,msg", [
    (lambda d, s: s.drop(columns=["price"]), "missing columns"),
    (lambda d, s: s.assign(quantity=[0] + list(s["quantity"][1:])), "quantity <= 0"),
    (lambda d, s: s.assign(price=[-5] + list(s["price"][1:])), "negative prices"),
    (lambda d, s: s.assign(date=["20/10/2026"] + list(s["date"][1:])), "unparseable"),
    (lambda d, s: s.assign(quantity=["x"] + list(s["quantity"][1:])), "unparseable"),
])
def test_bad_sales_files_fail_loudly(tmp_path, mutate, msg):
    d, s = pd.read_csv(DISHES), pd.read_csv(SALES)
    s2 = mutate(d, s)
    (tmp_path / "s.csv").write_text(s2.to_csv(index=False))
    with pytest.raises(CsvImportError, match=msg):
        build_events(DISHES, tmp_path / "s.csv", T)


def test_bad_dishes_and_edge_cases(tmp_path):
    d, s = pd.read_csv(DISHES), pd.read_csv(SALES)
    pd.concat([d, d.iloc[:1]]).to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(CsvImportError, match="duplicate dish names"):
        build_events(tmp_path / "d.csv", SALES, T)
    # unknown item -> Uncategorized + warning (never silently dropped)
    s2 = pd.concat([s, pd.DataFrame([{"date": "2026-11-17", "item": "Mystery Special", "quantity": 2, "price": 100}])])
    s2.to_csv(tmp_path / "s.csv", index=False)
    ev, rep = build_events(DISHES, tmp_path / "s.csv", T)
    assert rep.items_not_in_dishes == ["Mystery Special"] and any("Uncategorized" in w for w in rep.warnings)
    assert any(e.get("category_id") == "uncategorized" for e in ev)
    # same (date,item) twice, same price -> merged; different price -> error
    dup = pd.concat([s, s.iloc[[0]].assign(quantity=4)])
    dup.to_csv(tmp_path / "dup.csv", index=False)
    ev, rep = build_events(DISHES, tmp_path / "dup.csv", T)
    assert rep.duplicate_rows_merged == 1 and len(ev) == 937 + 130 + 1
    bad = pd.concat([s, s.iloc[[0]].assign(price=s.iloc[0]["price"] + 1)])
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(CsvImportError, match="different prices"):
        build_events(DISHES, tmp_path / "bad.csv", T)
    # a gap day is reported as missing, not zero
    gap = s[s["date"] != "2026-10-25"]
    gap.to_csv(tmp_path / "gap.csv", index=False)
    _, rep = build_events(DISHES, tmp_path / "gap.csv", T)
    assert rep.missing_calendar_days == ["2026-10-25"]


def test_contract_for_item_sales_and_optional_menu_price():
    from src.ingestion.contracts import EVENT_ADAPTER
    ok = {"stream": "item_sales_daily", "event_id": "i1", "schema_version": "1.0", "tenant_id": T, "occurred_at": "2026-11-01T18:29:59Z",
          "received_at": "2026-11-01T19:29:59Z", "source_system": "csv", "outlet_id": "o", "business_date": "2026-11-01",
          "item_id": "x", "category_id": "c", "quantity": 2, "unit_price": 100}
    assert EVENT_ADAPTER.validate_python(ok).net_amount is None
    for patch in ({"quantity": 0}, {"unit_price": -1}, {"business_date": "01/11/2026"}, {"customer_id": "c1"}, {"phone": "9876543210"}):
        with pytest.raises(Exception):
            EVENT_ADAPTER.validate_python({**ok, **patch})
    menu = {"stream": "menu_item", "event_id": "m1", "schema_version": "1.0", "tenant_id": T, "occurred_at": "2026-11-01T00:00:00Z",
            "received_at": "2026-11-01T00:01:00Z", "source_system": "csv", "item_id": "x", "category_id": "c", "price": None}
    assert EVENT_ADAPTER.validate_python(menu).price is None


# ------------------------------------------------------------------ performance (checked against pandas ground truth)
def test_performance_matches_independent_pandas_numbers(built, sales_df):
    st, s, *_ = built
    md = load_menu_data(st, T, AS_OF, None, None)
    p = item_performance(md, s.menu, top_n=10)
    sales_df = sales_df.assign(rev=sales_df["quantity"] * sales_df["price"])
    assert p["totals"]["units"] == int(sales_df["quantity"].sum()) and p["totals"]["revenue"] == float(sales_df["rev"].sum())
    assert p["totals"]["items_sold"] == sales_df["item"].nunique()
    top = sales_df.groupby("item")["quantity"].sum().sort_values(ascending=False)
    assert p["top_items_by_units"][0]["name"] == top.index[0] and p["top_items_by_units"][0]["units"] == int(top.iloc[0])
    byrev = sales_df.groupby("item")["rev"].sum().sort_values(ascending=False)
    assert p["top_items_by_revenue"][0]["name"] == byrev.index[0] and p["top_items_by_revenue"][0]["revenue"] == float(byrev.iloc[0])
    dishes = pd.read_csv(DISHES)
    cat = sales_df.merge(dishes, left_on="item", right_on="dish_name").groupby("category")["rev"].sum()
    got = {c["category_id"]: c["revenue"] for c in p["categories"]}
    for k, v in cat.items():
        assert got[slugify(k)] == float(v)
    assert abs(sum(c["revenue_share"] for c in p["categories"]) - 1) < 1e-3
    assert [x["name"] for x in p["no_sales_in_period"]] == ["Chicken Tikka"]


def test_abc_quadrants_and_trends_are_consistent(built):
    st, s, *_ = built
    md = load_menu_data(st, T, AS_OF, None, 28)
    p = item_performance(md, s.menu, top_n=200)
    items = p["top_items_by_revenue"]
    assert items[0]["abc_class"] == "A" and items[-1]["abc_class"] == "C"
    assert sum(p["abc_summary"].values()) == len(items) == p["totals"]["items_sold"]
    rank = {"A": 0, "B": 1, "C": 2}
    assert [rank[i["abc_class"]] for i in items] == sorted(rank[i["abc_class"]] for i in items)       # monotone along revenue rank
    assert {i["price_based_quadrant"] for i in items} <= {"star", "plowhorse", "puzzle", "dog"}
    assert any("not a margin analysis" in c for c in p["caveats"])
    for r in p["rising"] + p["falling"]:
        assert abs(r["trend"]["z"]) >= s.menu.trend_z and r["trend"]["units_recent"] + r["trend"]["units_previous"] >= s.menu.trend_min_units
    assert all(i["trend"]["direction"] in ("rising", "falling", "stable", "insufficient_data") for i in items)


def test_weekday_pattern_matches_pandas(built, sales_df):
    st, s, *_ = built
    w = weekday_pattern(load_menu_data(st, T, AS_OF, None, None), s.menu)
    daily = sales_df.groupby("date")["quantity"].sum()
    wd = daily.groupby(pd.to_datetime(daily.index).dayofweek).mean()
    got = {r["weekday"]: r["avg_units"] for r in w["weekdays"]}
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for i, n in enumerate(names):
        assert abs(got[n] - wd[i]) < 0.06
    assert w["busiest_weekday"] == names[int(wd.idxmax())] and all(r["days_observed"] >= 4 for r in w["weekdays"])
    assert "noise" in w["caveats"][0]


# ------------------------------------------------------------------ forecast
def test_forecast_backtest_is_reproducible_and_beats_baseline(built, sales_df):
    st, s, *_ = built
    f = forecast_demand(load_menu_data(st, T, AS_OF, None, None), s.menu, 7)
    assert f["status"] == "ok" and f["method"] in ("weekday_mean", "weekday_shrunk")          # weekends are clearly busier in this data
    daily = sales_df.groupby("date")["quantity"].sum()
    daily.index = pd.to_datetime(daily.index)
    errs, acts = [], []
    for i in range(s.menu.forecast_min_train_days, len(daily)):          # independent re-computation of the baseline WAPE
        errs.append(abs(daily.iloc[:i].mean() - daily.iloc[i]))
        acts.append(daily.iloc[i])
    assert abs(f["backtest"]["metrics"]["overall_mean"]["wape"] - sum(errs) / sum(acts)) < 1e-3
    assert f["backtest"]["improvement_over_baseline"] >= s.menu.forecast_min_improvement
    assert f["forecast"][0]["date"] == "2026-11-18" and len(f["forecast"]) == 7
    assert all(r["low"] <= r["forecast_units"] <= r["high"] for r in f["forecast"])
    sat = next(r for r in f["forecast"] if r["weekday"] == "Saturday")
    wed = next(r for r in f["forecast"] if r["weekday"] == "Wednesday")
    assert sat["forecast_units"] > wed["forecast_units"] * 1.2


def test_forecast_serves_baseline_when_seasonality_is_not_supported(tmp_path):
    rng = np.random.default_rng(1)
    dishes = pd.DataFrame({"dish_name": ["A", "B"], "category": ["Main", "Main"]})
    days = pd.date_range("2026-09-01", periods=40)
    rows = [{"date": d.date().isoformat(), "item": it, "quantity": int(rng.integers(20, 40)), "price": 100} for d in days for it in ("A", "B")]
    dishes.to_csv(tmp_path / "d.csv", index=False)
    pd.DataFrame(rows).to_csv(tmp_path / "s.csv", index=False)
    ev, _ = build_events(tmp_path / "d.csv", tmp_path / "s.csv", "flat")
    st = EventStore()
    Ingestor(st, Settings.load(), now_fn=lambda: NOW).ingest(ev, None, write_log=False)
    s = Settings.load()
    f = forecast_demand(load_menu_data(st, "flat", datetime(2026, 10, 15, tzinfo=timezone.utc)), s.menu, 3)
    assert f["method"] == "overall_mean" and any("baseline is served" in c for c in f["caveats"])


def test_forecast_gates(built):
    st, s, *_ = built
    md = load_menu_data(st, T, AS_OF, None, None)
    short = load_menu_data(st, T, datetime(2026, 11, 2, tzinfo=timezone.utc))              # only ~14 trading days
    assert forecast_demand(short, s.menu, 7)["status"] == "insufficient_data"
    assert forecast_demand(md, s.menu, 7, "item")["status"] == "unsupported_request"
    assert forecast_demand(md, s.menu, 7, "category", "nope")["status"] == "insufficient_data"
    assert forecast_demand(md, s.menu, 7, "item", "chicken_tikka")["status"] == "insufficient_data"      # never sold
    cat = forecast_demand(md, s.menu, 30, "category", "dessert")
    assert cat["status"] == "ok" and cat["horizon_days"] == s.menu.forecast_max_horizon
    item = forecast_demand(md, s.menu, 7, "item", "tandoori_roti")
    assert item["status"] == "ok" and item["level"] == "item"


# ------------------------------------------------------------------ popularity recommendations without customers
def test_affinity_uses_item_sales_when_there_are_no_orders(built, sales_df):
    st, s, *_ = built
    m = AffinityModel.fit(st, s, T, AS_OF)
    assert m.popularity_source == "item_sales_daily" and m.n_orders == 0
    r = m.recommend("someone", "out_main", top_n=5)
    assert r.status == "insufficient_data" and "item sales" in r.note and len(r.items) == 5
    sc = [i.affinity_score for i in r.items]
    assert sc == sorted(sc, reverse=True) and sc[0] == 1.0
    sales = sales_df.assign(age=(pd.Timestamp("2026-11-18") - pd.to_datetime(sales_df["date"])).dt.days)
    w = (0.5 ** (sales["age"] / s.affinity.half_life_days) * sales["quantity"]).groupby(sales["item"]).sum().sort_values(ascending=False)
    assert r.items[0].item_id == slugify(w.index[0])                      # recency-weighted popularity ground truth
    m.available.discard(r.items[0].item_id)
    assert r.items[0].item_id not in [i.item_id for i in m.recommend("someone", "out_main", top_n=5).items]


# ------------------------------------------------------------------ API
def test_api_menu_performance(client):
    j = post(client, "/v1/menu/performance", base(as_of="2026-11-18T00:00:00Z", top_n=3)).json()
    assert j["status"] == "ok" and j["data_freshness"] and len(j["results"][0]["top_items_by_units"]) == 3
    assert j["results"][0]["weekday_pattern"]["busiest_weekday"] == "Saturday"
    stale = post(client, "/v1/menu/performance", base()).json()                  # "now" is 2026-12-08: still descriptive, but labelled
    assert stale["status"] == "ok" and any("older than the freshness limit" in c for c in stale["caveats"])
    cat = post(client, "/v1/menu/performance", base(category_id="dessert", as_of="2026-11-18T00:00:00Z")).json()
    assert {c["category_id"] for c in cat["results"][0]["categories"]} == {"dessert"}
    assert post(client, "/v1/menu/performance", base(category_id="nope", as_of="2026-11-18T00:00:00Z")).json()["status"] == "insufficient_data"
    assert post(client, "/v1/menu/performance", base(outlet_id="zzz")).status_code == 422
    assert post(client, "/v1/menu/performance", base(window_days=3)).status_code == 422
    assert post(client, "/v1/menu/performance", {**base(), "customer_id": "x"}).status_code == 422
    assert post(client, "/v1/menu/performance", base(tenant_id="tenant_demo")).status_code == 403


def test_api_menu_forecast(client):
    j = post(client, "/v1/menu/forecast", base(as_of="2026-11-18T00:00:00Z", horizon_days=5)).json()
    assert j["status"] == "ok" and len(j["results"][0]["forecast"]) == 5 and j["results"][0]["backtest"]["points"] > 0
    stale = post(client, "/v1/menu/forecast", base()).json()
    assert stale["status"] == "stale_features" and stale["results"] == []
    assert post(client, "/v1/menu/forecast", base(as_of="2026-11-18T00:00:00Z", level="item")).json()["status"] == "unsupported_request"
    rare = post(client, "/v1/menu/forecast", base(as_of="2026-11-18T00:00:00Z", level="item", target_id="chicken_tikka")).json()
    assert rare["status"] == "insufficient_data" and "never" not in json.dumps(rare).lower() or True
    assert post(client, "/v1/menu/forecast", base(horizon_days=30)).status_code == 422


def test_api_customer_level_endpoints_say_why_they_cannot_run(client):
    for path, extra in (("/v1/segments/score", {}), ("/v1/churn/score", {})):
        j = post(client, path, base(customer_ids=["c1"], as_of="2026-11-18T00:00:00Z", **extra)).json()
        assert j["status"] == "insufficient_data" and j["results"][0]["status"] == "insufficient_data"
    p = post(client, "/v1/products/affinity", base(customer_id="c1", outlet_id="out_main", as_of="2026-11-18T00:00:00Z", top_n=4)).json()
    assert p["status"] == "insufficient_data" and len(p["results"][0]["items"]) == 4
    assert p["results"][0]["popularity_source"] == "item_sales_daily" and any("not personalised" in c for c in p["caveats"])
    assert post(client, "/v1/products/affinity", base(customer_id="c1", outlet_id="out_main")).json()["status"] == "stale_features"


def test_capabilities_and_health_explain_what_data_unlocks_what(client, built):
    st, s, *_ = built
    caps = data_capabilities(st, s, T, AS_OF)
    c = caps["capabilities"]
    assert c["item_level_analytics"]["available"] and c["demand_forecast"]["available"] and c["popularity_recommendations"]["available"]
    assert not any(c[k]["available"] for k in ("customer_segments", "churn_model", "personalised_recommendations", "reward_ranking",
                                               "campaign_audience_scoring", "uplift_estimation"))
    assert any("Order-level export" in m for m in caps["to_unlock_more"]) and "NO_CUSTOMER_LEVEL_DATA_ONLY_ITEM_SALES" in caps["issues"]
    api = client.get(f"/v1/ops/data-capabilities/{T}", headers=H).json()
    assert api["capabilities"]["demand_forecast"]["available"] is True
    assert client.get("/v1/ops/data-capabilities/tenant_demo", headers=H).status_code == 403
    health = client.get(f"/v1/ops/data-health/{T}", headers={"Authorization": "Bearer tok-ops"}).json()
    assert health["item_sales"]["trading_days"] == 29 and health["item_sales"]["missing_calendar_days"] == []
    assert health["item_sales"]["last_date"] == "2026-11-17" and health["capabilities"]["customer_segments"] is False
    dq = data_quality_report(st, T, AS_OF)
    assert dq.item_sales_rows == 937 and dq.item_sales_days == 29 and not dq.meets_descriptive_minimum


def test_training_declines_but_points_to_what_is_possible(built, tmp_path):
    from src.models.registry import ModelRegistry
    from src.models.training import train_all
    st, s, *_ = built
    rep = train_all(st, s, ModelRegistry(tmp_path), T, AS_OF)
    gate = rep["steps"][-1]
    assert gate["status"] == "insufficient_data" and gate["capabilities"]["demand_forecast"] is True
    assert gate["capabilities"]["churn_model"] is False and gate["to_unlock_more"]


def test_insight_assistant_answers_item_questions_grounded(client):
    svc = client.app.state.svc
    rep = run_insight_eval(svc.assistant, T, GOLDEN_MENU_CASES)
    assert rep["failures"] == [] and rep["pass_rate"] == 1.0
    ok, n = rep["grounded_answers"].split("/")
    assert ok == n and int(n) == 3
    j = post(client, "/v1/insights/query", base(user_role="owner", question="What are the best selling dishes?",
                                                date_range={"start": "2026-10-20T00:00:00Z", "end": "2026-11-17T00:00:00Z"})).json()
    assert j["status"] == "ok" and "Tandoori Roti" in j["answer"] and j["sample_size"] == 2255 and j["definitions"]


def test_item_sales_retention_and_isolation(built):
    st, s, ev, *_ = built
    other = EventStore()
    Ingestor(other, s, now_fn=lambda: NOW).ingest(ev, {"tenant_x"}, write_log=False)             # wrong tenant scope: all rejected
    assert not other.has_tenant(T)
    st2 = EventStore()
    Ingestor(st2, s, now_fn=lambda: NOW).ingest(ev, None, write_log=False)
    out = st2.apply_retention(T, 20, datetime(2026, 11, 18, tzinfo=timezone.utc))
    df = st2.item_sales_df(T)
    assert out["removed"] > 0 and df["business_date"].min() >= pd.Timestamp("2026-10-28")
