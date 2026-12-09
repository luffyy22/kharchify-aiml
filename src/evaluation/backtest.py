"""Backtests that implement the acceptance gates in spec section 10 (always compared against simple baselines)."""
from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.features.compute import build_snapshot, visit_orders
from src.ingestion.store import EventStore
from src.models.affinity import AffinityModel
from src.models.segmentation import segment_customers
from src.ranking.filters import RewardCandidate
from src.ranking.rewards import RewardHistory, rank_rewards


# ------------------------------------------------------------------ ranking metrics
def recall_at_k(rec: list[str], rel: set[str], k: int) -> float:
    return len(set(rec[:k]) & rel) / len(rel) if rel else 0.0


def hit_at_k(rec: list[str], rel: set[str], k: int) -> float:
    return float(bool(set(rec[:k]) & rel))


def ndcg_at_k(rec: list[str], rel: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(rec[:k]) if r in rel)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal if ideal else 0.0


def precision_recall_at_k_fraction(y: np.ndarray, p: np.ndarray, fracs=(0.05, 0.10, 0.20)) -> list[dict]:
    y, p = np.asarray(y), np.asarray(p)
    out, pos = [], max(int(y.sum()), 1)
    order = np.argsort(-p)
    for f in fracs:
        n = max(1, int(len(y) * f))
        top = y[order[:n]]
        out.append({"top_fraction": f, "precision": round(float(top.mean()), 4), "recall": round(float(top.sum() / pos), 4)})
    return out


# ------------------------------------------------------------------ affinity vs popularity (temporal holdout)
def affinity_backtest(store: EventStore, settings: Settings, tenant_id: str, split: datetime, test_days: int = 30,
                      k: int = 5, min_history_orders: int = 2) -> dict:
    model = AffinityModel.fit(store, settings, tenant_id, split)
    end = split + timedelta(days=test_days)
    future = visit_orders(store, settings, tenant_id, end)
    future = future[future["completed_at"] > pd.Timestamp(split)]
    lines = store.lines_df(tenant_id, set(future["event_id"]))
    if lines.empty:
        return {"status": "insufficient_data"}
    fl = lines.merge(future[["event_id", "customer_id", "outlet_id"]], on="event_id")
    rel_by_cust = fl.groupby("customer_id")["item_id"].apply(set).to_dict()
    outlet_of = fl.groupby("customer_id")["outlet_id"].agg(lambda s: s.value_counts().index[0]).to_dict()
    avail = sorted(model.available)
    pop_by_outlet = {o: sorted(w, key=lambda i: -w[i]) for o, w in model.pop_outlet.items()}
    global_pop = sorted(avail, key=lambda i: -sum(w.get(i, 0) for w in model.pop_outlet.values()))
    rows, rec_model, rec_pop = [], set(), set()
    for cid, rel in rel_by_cust.items():
        if model.cust_orders.get(cid, 0) < min_history_orders:
            continue
        outlet = outlet_of[cid]
        m = [i.item_id for i in model.recommend(cid, outlet, top_n=k).items]
        b = [i for i in pop_by_outlet.get(outlet, global_pop) if i in model.available][:k]
        rec_model |= set(m)
        rec_pop |= set(b)
        rows.append({"recall_m": recall_at_k(m, rel, k), "recall_b": recall_at_k(b, rel, k), "hit_m": hit_at_k(m, rel, k),
                     "hit_b": hit_at_k(b, rel, k), "ndcg_m": ndcg_at_k(m, rel, k), "ndcg_b": ndcg_at_k(b, rel, k)})
    if not rows:
        return {"status": "insufficient_data"}
    d = pd.DataFrame(rows).mean().round(4).to_dict()
    cov = lambda s: round(len(s) / max(len(avail), 1), 4)    # noqa: E731
    return {"status": "ok", "k": k, "customers_evaluated": len(rows),
            "model": {"recall": d["recall_m"], "hit_rate": d["hit_m"], "ndcg": d["ndcg_m"], "catalogue_coverage": cov(rec_model)},
            "popularity_baseline": {"recall": d["recall_b"], "hit_rate": d["hit_b"], "ndcg": d["ndcg_b"], "catalogue_coverage": cov(rec_pop)},
            "beats_popularity_baseline": bool(d["ndcg_m"] > d["ndcg_b"]),
            "gate": "Acceptance requires beating the popularity baseline on a temporal holdout; otherwise serve the baseline."}


# ------------------------------------------------------------------ reward guardrail simulation + replay
def reward_guardrail_simulation(settings: Settings, n: int = 500, seed: int = 5) -> dict:
    """Property check: whatever the candidate mix, no ineligible reward is ever returned; cost stays inside caps."""
    rng = np.random.default_rng(seed)
    now = datetime(2026, 11, 20, 12, tzinfo=__import__("datetime").timezone.utc)
    row = pd.Series({"n_orders_total": 6.0})
    violations, costs = 0, []
    for _ in range(n):
        cands = []
        for j in range(int(rng.integers(2, 9))):
            kind = rng.choice(["ok", "expired", "future", "inactive", "wrong_outlet", "budget", "cap"])
            kw = dict(reward_id=f"r{j}", reward_type=str(rng.choice(["discount_percent", "free_item", "cashback"])),
                      cost_estimate=float(rng.uniform(5, 200)))
            if kind == "expired":
                kw["active_to"] = now - timedelta(days=1)
            elif kind == "future":
                kw["active_from"] = now + timedelta(days=1)
            elif kind == "inactive":
                kw["active"] = False
            elif kind == "wrong_outlet":
                kw["eligible_outlets"] = ["other"]
            elif kind == "budget":
                kw["budget_remaining"] = kw["cost_estimate"] / 2
            elif kind == "cap":
                kw["max_cost_per_customer"] = kw["cost_estimate"] / 2
            cands.append((kind, RewardCandidate(**kw)))
        r = rank_rewards("c", "out_1", [c for _, c in cands], now, settings, "At Risk", row, None, None,
                         str(rng.choice(["retention", "revenue", "margin"])))
        ok_ids = {c.reward_id for kind, c in cands if kind == "ok"}
        violations += sum(x.reward_id not in ok_ids for x in r.ranked)
        costs += [next(c.cost_estimate for _, c in cands if c.reward_id == x.reward_id) for x in r.ranked[:1]]
    return {"trials": n, "ineligible_returned": int(violations), "mean_top1_cost": round(float(np.mean(costs)), 2) if costs else None,
            "passes": violations == 0}


def reward_replay(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime, k: int = 3) -> dict:
    """NAIVE replay on logged exposures (indicative only): does the ranker place the reward type that the customer
    actually redeemed near the top? Uses history strictly before each campaign (no leakage). Beats a rule-only baseline?"""
    camp = store.campaign_df(tenant_id, as_of)
    rewards = [r for r in store.rewards(tenant_id).values() if r.active]
    if camp.empty or len(rewards) < 2:
        return {"status": "insufficient_data"}
    rtype = {r.reward_id: r.reward_type for r in rewards}
    cands = [RewardCandidate(reward_id=r.reward_id, reward_type=r.reward_type, cost_estimate=r.cost_estimate,
                             eligible_category_ids=r.eligible_category_ids) for r in rewards]
    hits = {"ranker": [], "rule_only": [], "random": []}
    for cid in camp["campaign_id"].unique():
        c = camp[camp["campaign_id"] == cid]
        asg = c[c["event_type"] == "assigned"]
        if asg.empty:
            continue
        t0 = asg["occurred_at"].min().to_pydatetime()
        red = c[c["event_type"] == "redeemed"].dropna(subset=["offer_id"]).drop_duplicates("customer_id")
        if len(red) < 5:
            continue
        snap = build_snapshot(store, settings, tenant_id, t0)
        segs = segment_customers(snap.frame, settings.segments, t0)
        hist = RewardHistory(store, settings, tenant_id, t0, {k_: v.segment_label for k_, v in segs.items()})
        for _, r in red.iterrows():
            if r["customer_id"] not in segs or r["offer_id"] not in rtype:
                continue
            seg = segs[r["customer_id"]].segment_label
            row = snap.frame.loc[r["customer_id"]]
            for name, h in (("ranker", hist), ("rule_only", None)):
                rk = rank_rewards(r["customer_id"], "out_1", cands, t0, settings, seg, row, None, h, top_n=len(cands))
                order = [x.reward_id for x in rk.ranked]
                hits[name].append(float(r["offer_id"] in order[:k]))
            hits["random"].append(min(1.0, k / len(cands)))
    if not hits["ranker"]:
        return {"status": "insufficient_data"}
    out = {n: round(float(np.mean(v)), 4) for n, v in hits.items()}
    return {"status": "ok", "hit_rate_at_k": out, "k": k, "n": len(hits["ranker"]),
            "ranker_beats_rule_baseline": out["ranker"] > out["rule_only"],
            "caveat": "Replay on a logged policy (one offer per customer) cannot show causal benefit; run a randomized "
                      "reward test before claiming improvement in production."}


# ------------------------------------------------------------------ response model vs random/segment baselines
def response_baselines(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime, window: int = 14) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    from src.evaluation.metrics import expected_calibration_error
    from src.features.compute import FEATURE_COLUMNS
    from src.models.campaign import _campaign_dataset, train_response_model
    from src.common.types import InsufficientDataError

    ds = _campaign_dataset(store, settings, tenant_id, as_of, window, randomized_only=False)
    ds = ds[ds["exposed"] == 1].reset_index(drop=True) if not ds.empty else ds
    if len(ds) < 100 or ds["redeemed"].sum() < 10:
        return {"status": "insufficient_data"}
    rng = np.random.default_rng(3)
    idx = rng.permutation(len(ds))
    tr, te = ds.iloc[idx[: int(.7 * len(ds))]], ds.iloc[idx[int(.7 * len(ds)):]]
    segs = segment_customers(ds[FEATURE_COLUMNS].set_axis(ds.index), settings.segments, as_of)
    seg = pd.Series({int(i): s.segment_label for i, s in segs.items()})   # segment_customers keys are str(index)
    rate = tr.assign(seg=seg.loc[tr.index].values).groupby("seg")["redeemed"].mean()
    prior = float(tr["redeemed"].mean())
    p_seg = seg.loc[te.index].map(rate).fillna(prior).to_numpy(float)
    p_rand = rng.random(len(te))
    y = te["redeemed"].to_numpy()
    def rep(p):
        return {"pr_auc": round(float(average_precision_score(y, p)), 4),
                "roc_auc": round(float(roc_auc_score(y, p)), 4) if len(set(y)) == 2 else None,
                "precision_at_top10pct": precision_recall_at_k_fraction(y, p, (0.1,))[0]["precision"]}
    out = {"status": "ok", "test_rows": len(te), "base_rate": round(float(y.mean()), 4),
           "random_baseline": rep(p_rand), "segment_baseline": rep(p_seg)}
    try:
        m, r = train_response_model(store, settings, tenant_id, as_of, window)
        out["model"] = r["test"]
        out["model_beats_segment_baseline"] = bool((r["test"]["pr_auc"] or 0) > out["segment_baseline"]["pr_auc"])
    except InsufficientDataError as e:
        out["model"] = f"not trained: {e}"
    return out
