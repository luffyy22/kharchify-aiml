"""Deterministic synthetic restaurant data in the v1.0 event contract.

Used by tests, the demo script and offline evaluation of the pipeline. It is NOT real Kharchify data and the
resulting metrics say nothing about production performance.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

UTC = timezone.utc
DEFAULT_END = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
CATEGORIES = ["starters", "mains", "biryani", "breads", "desserts", "beverages"]


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_tenant_events(tenant_id: str = "tenant_demo", n_customers: int = 700, days: int = 420,
                           end: datetime | None = None, seed: int = 7, campaign: bool = True,
                           uplift_at_risk: float = 0.20, uplift_other: float = 0.03) -> list[dict]:
    rng = np.random.default_rng(seed)
    end = end or DEFAULT_END
    start = (end - timedelta(days=days)).replace(hour=0, minute=0, second=0, microsecond=0)
    ev: list[dict] = []
    counter = 0

    def mk(stream: str, occurred: datetime, received: datetime | None = None, **kw) -> dict:
        nonlocal counter
        counter += 1
        d = {"stream": stream, "event_id": f"{tenant_id}-{stream}-{counter}", "schema_version": "1.0",
             "tenant_id": tenant_id, "occurred_at": _iso(occurred),
             "received_at": _iso(received or occurred + timedelta(minutes=2)), "source_system": "kharchify-core"}
        d.update(kw)
        return d

    t0 = start - timedelta(days=1)
    outlets = ["out_1", "out_2"]
    for o in outlets:
        ev.append(mk("outlet", t0, outlet_id=o, timezone="Asia/Kolkata", currency="INR",
                     region="IN-MH", business_type="restaurant"))
    menu: dict[str, tuple[str, float]] = {}
    for ci, cat in enumerate(CATEGORIES):
        for k in range(6):
            iid = f"item_{cat[:3]}_{k}"
            price = float(rng.integers(60, 450))
            menu[iid] = (cat, price)
            ev.append(mk("menu_item", t0, item_id=iid, category_id=cat, name=f"{cat} {k}", price=price,
                         active=True, available=True, tags=[]))
    items_by_cat = {c: [i for i, (cc, _) in menu.items() if cc == c] for c in CATEGORIES}
    rewards = [
        ("rw_pct10", "discount_percent", 40.0), ("rw_flat100", "discount_flat", 100.0),
        ("rw_free_dessert", "free_item", 70.0), ("rw_cashback50", "cashback", 50.0),
        ("rw_points2x", "points_multiplier", 25.0), ("rw_vip_bonus", "tier_bonus", 60.0),
    ]
    for rid, rtype, cost in rewards:
        ev.append(mk("reward", t0, reward_id=rid, reward_type=rtype, description=rid, cost_estimate=cost,
                     active=True, active_from=_iso(t0), active_to=_iso(end + timedelta(days=365)),
                     eligible_outlets=[], eligible_item_ids=[], eligible_category_ids=
                     ["desserts"] if rtype == "free_item" else []))

    lam = rng.lognormal(mean=np.log(1.4), sigma=0.6, size=n_customers)       # visits per 30d
    created_day = rng.integers(0, max(days - 30, 1), size=n_customers)
    churner = rng.random(n_customers) < 0.55
    churn_day = created_day + rng.exponential(150, size=n_customers)
    p_disc = rng.choice([0.05, 0.1, 0.2, 0.45, 0.7], size=n_customers, p=[.3, .25, .2, .15, .1])
    p_del = rng.choice([0.0, 0.2, 0.6], size=n_customers, p=[.4, .4, .2])
    favs = [rng.choice(len(CATEGORIES), size=2, replace=False) for _ in range(n_customers)]
    home = rng.choice(outlets, size=n_customers, p=[.6, .4])
    day_idx = np.arange(days + 1)
    order_no = 0
    cust_orders: dict[str, list[datetime]] = {}

    def add_order(cid: str, i: int, when_local_day: datetime, force_discount: bool = False) -> datetime | None:
        nonlocal order_no
        hour = int(rng.choice([12, 13, 14, 19, 20, 21, 22], p=[.15, .15, .1, .15, .2, .15, .1]))
        created = when_local_day.replace(hour=0, minute=0) + timedelta(hours=hour, minutes=int(rng.integers(0, 60))) \
            - timedelta(hours=5, minutes=30)
        completed = created + timedelta(minutes=int(rng.integers(25, 70)))
        if completed > end:
            return None
        order_no += 1
        oid = f"ord_{order_no}"
        n_lines = int(rng.integers(1, 5))
        lines, gross = [], 0.0
        for li in range(n_lines):
            cat = CATEGORIES[int(rng.choice(favs[i]))] if rng.random() < 0.7 else str(rng.choice(CATEGORIES))
            iid = str(rng.choice(items_by_cat[cat]))
            qty = float(rng.integers(1, 3))
            amt = qty * menu[iid][1]
            gross += amt
            lines.append((f"{oid}_l{li}", iid, cat, qty, amt))
        disc = round(gross * float(rng.uniform(0.1, 0.25)), 2) if (force_discount or rng.random() < p_disc[i]) else 0.0
        net = round(gross - disc, 2)
        tax = round(0.05 * net, 2)
        outlet = home[i] if rng.random() < 0.8 else str(rng.choice(outlets))
        channel = "delivery" if rng.random() < p_del[i] else str(rng.choice(["dine_in", "takeaway"]))
        late = rng.random() < 0.02
        recv = completed + (timedelta(days=int(rng.integers(2, 5))) if late else timedelta(minutes=int(rng.integers(1, 6))))
        line_dicts = [{"line_id": a, "item_id": b, "category_id": c, "quantity": d,
                       "net_line_amount": round(e * (1 - disc / gross), 2) if gross else e,
                       "discount": round(e * disc / gross, 2) if gross else 0.0} for a, b, c, d, e in lines]
        base_order = dict(order_id=oid, outlet_id=outlet, customer_id=cid, created_at=_iso(created),
                          completed_at=_iso(completed), channel=channel, gross_amount=round(gross, 2),
                          discount=disc, tax=tax, lines=line_dicts)
        ev.append(mk("order", completed, recv, status="completed", net_amount=net, refund_amount=0.0, **base_order))
        points = int(net // 10)
        ev.append(mk("loyalty", completed, recv, customer_id=cid, event_type="earn", points_delta=points,
                     source_order_id=oid, outlet_id=outlet, status="posted"))
        if rng.random() < 0.05:
            rid = str(rng.choice([r[0] for r in rewards]))
            ev.append(mk("loyalty", completed, recv, customer_id=cid, event_type="redeem", points_delta=-100,
                         reward_id=rid, source_order_id=oid, outlet_id=outlet, status="posted"))
        if rng.random() < 0.03:
            full = rng.random() < 0.3
            ev.append(mk("order", completed + timedelta(days=int(rng.integers(1, 3))),
                         status="refunded" if full else "partially_refunded", net_amount=net,
                         refund_amount=round(gross if full else 0.4 * net, 2), **base_order))
        if rng.random() < 0.05:
            ev.append(mk("feedback", completed, feedback_id=f"fb_{order_no}", customer_id=cid, order_id=oid,
                         rating=int(rng.integers(1, 6)), category="food", text_consent=False))
        cust_orders.setdefault(cid, []).append(completed)
        return completed

    for i in range(n_customers):
        cid = f"cust_{i:05d}"
        c0 = int(created_day[i])
        rate = np.where(day_idx >= c0, lam[i] / 30, 0.0)
        if churner[i]:
            rate = rate * np.clip((churn_day[i] - day_idx) / 45, 0, 1)
        counts = rng.poisson(rate)
        counts[c0] = max(counts[c0], 1)
        ev.append(mk("customer", start + timedelta(days=c0), customer_id=cid,
                     created_at=_iso(start + timedelta(days=c0)), preferred_language=str(rng.choice(["en", "hi", "mr"]))))
        for d in np.nonzero(counts)[0]:
            for _ in range(int(counts[d])):
                add_order(cid, i, start + timedelta(days=int(d)))
        r = rng.random()
        ts = start + timedelta(days=c0)
        if r < 0.70:
            ev.append(mk("consent", ts, customer_id=cid, purpose="marketing", channel="whatsapp",
                         status="granted", captured_at=_iso(ts), source="qr_signup"))
        elif r < 0.80:
            ev.append(mk("consent", ts, customer_id=cid, purpose="marketing", channel="any",
                         status="granted", captured_at=_iso(ts), source="pos"))
        elif r < 0.88:
            ev.append(mk("consent", ts, customer_id=cid, purpose="marketing", channel="whatsapp",
                         status="granted", captured_at=_iso(ts), source="qr_signup"))
            w = ts + timedelta(days=int(rng.integers(5, 60)))
            ev.append(mk("consent", w, customer_id=cid, purpose="marketing", channel="whatsapp",
                         status="withdrawn", captured_at=_iso(w), source="opt_out_reply", withdrawn_at=_iso(w)))

    if campaign and days >= 300:
        tc = end - timedelta(days=100)
        eligible = [c for c, ts in cust_orders.items() if any(tc - timedelta(days=180) < t <= tc for t in ts)]
        for cid in eligible:
            i = int(cid.split("_")[1])
            treat = rng.random() < 0.5
            arm = "treatment" if treat else "control"
            ev.append(mk("campaign", tc, campaign_id="camp_winback_1", customer_id=cid, event_type="assigned",
                         arm=arm, offer_id="rw_pct10", randomized=True, channel="whatsapp"))
            if not treat:
                continue
            ev.append(mk("campaign", tc + timedelta(hours=1), campaign_id="camp_winback_1", customer_id=cid,
                         event_type="sent", arm=arm, offer_id="rw_pct10", channel="whatsapp"))
            if rng.random() < 0.95:
                ev.append(mk("campaign", tc + timedelta(hours=2), campaign_id="camp_winback_1", customer_id=cid,
                             event_type="delivered", arm=arm, offer_id="rw_pct10", channel="whatsapp"))
                if rng.random() < 0.6:
                    ev.append(mk("campaign", tc + timedelta(hours=5), campaign_id="camp_winback_1", customer_id=cid,
                                 event_type="viewed", arm=arm, offer_id="rw_pct10", channel="whatsapp"))
            prior = [t for t in cust_orders[cid] if t <= tc]
            since = (tc - max(prior)).days if prior else 999
            p = uplift_at_risk if 30 <= since <= 120 else uplift_other
            if rng.random() < p:
                day = tc + timedelta(days=int(rng.integers(1, 13)))
                done = add_order(cid, i, day.replace(hour=0, minute=0), force_discount=True)
                if done is not None:
                    ev.append(mk("campaign", done, campaign_id="camp_winback_1", customer_id=cid,
                                 event_type="redeemed", arm=arm, offer_id="rw_pct10", channel="whatsapp"))
        # a smaller, NON-randomized targeted campaign (for selection-bias / validity guard tests)
        tb = end - timedelta(days=60)
        for cid in eligible[:120]:
            ev.append(mk("campaign", tb, campaign_id="camp_vip_targeted", customer_id=cid, event_type="assigned",
                         arm="none", offer_id="rw_vip_bonus", randomized=False, channel="whatsapp"))
            ev.append(mk("campaign", tb + timedelta(hours=1), campaign_id="camp_vip_targeted", customer_id=cid,
                         event_type="sent", arm="none", offer_id="rw_vip_bonus", channel="whatsapp"))
    return ev


def build_store(events: list[dict], settings=None, now: datetime | None = None):
    """Convenience: ingest events into a fresh store. Returns (store, ingestor, report)."""
    from src.common.config import Settings
    from src.ingestion.pipeline import Ingestor
    from src.ingestion.store import EventStore

    settings = settings or Settings.load()
    store = EventStore()
    ing = Ingestor(store, settings, now_fn=lambda: now or (DEFAULT_END + timedelta(days=1)))
    rep = ing.ingest(events, tenant_scope=None, write_log=False)
    return store, ing, rep
