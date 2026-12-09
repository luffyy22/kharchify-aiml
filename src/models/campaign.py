"""Campaign audience scoring and incremental-uplift estimation (spec 5.5).

* Response propensity != uplift. Propensity answers "who tends to redeem"; uplift answers "who changes behaviour
  because of the offer" and needs a randomized (or otherwise defensible) control group.
* Uplift is only estimated when assignment was logged BEFORE sending, arms are clean, the observation window is
  complete and arm sizes meet the gate. Otherwise a validity_status explains why no causal number is returned.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier

from src.common.config import Settings
from src.common.types import HIGH_LEVEL_CAVEAT_PROPENSITY, InsufficientDataError
from src.evaluation.metrics import classification_report, qini_auc
from src.features.compute import CHURN_FEATURES, build_snapshot, visit_orders
from src.ingestion.store import EventStore, _to_utc
from src.models.churn import PlattCalibrator, _fit_calibrator

VALID = {"valid_randomized", "valid_with_warnings"}


# ====================================================================== uplift estimation
@dataclass
class UpliftEstimate:
    campaign_id: str
    validity_status: str
    sample_size: dict
    uplift_estimate: Optional[dict]
    interval: Optional[dict]
    funnel: dict
    caveats: list[str] = field(default_factory=list)
    descriptive: dict = field(default_factory=dict)
    outcome_window_days: int = 14


def _outcomes(store: EventStore, settings: Settings, tenant_id: str, asg: pd.DataFrame, window: int,
              as_of: datetime) -> pd.DataFrame:
    orders = visit_orders(store, settings, tenant_id, as_of)
    orders = orders.assign(net_corrected=(orders["net_amount"] - orders["refund_amount"]).clip(lower=0))
    m = asg[["customer_id", "t0"]].merge(orders[["customer_id", "completed_at", "net_corrected"]], on="customer_id", how="left")
    post = m[(m["completed_at"] > m["t0"]) & (m["completed_at"] <= m["t0"] + pd.Timedelta(days=window))]
    pre = m[(m["completed_at"] <= m["t0"]) & (m["completed_at"] > m["t0"] - pd.Timedelta(days=180))]
    out = asg.set_index("customer_id").copy()
    out["conv"] = post.groupby("customer_id").size().reindex(out.index).fillna(0).clip(upper=1)
    out["rev"] = post.groupby("customer_id")["net_corrected"].sum().reindex(out.index).fillna(0.0)
    out["pre_orders"] = pre.groupby("customer_id").size().reindex(out.index).fillna(0.0)
    out["pre_spend"] = pre.groupby("customer_id")["net_corrected"].sum().reindex(out.index).fillna(0.0)
    return out


def assess_design(camp: pd.DataFrame, campaign_id: str, window: int, as_of: datetime, settings: Settings,
                  treatment_arm: str = "treatment", control_arm: str = "control",
                  expected_treatment_share: float | None = None) -> tuple[str, list[str], pd.DataFrame, dict]:
    cfg = settings.campaigns
    c = camp[camp["campaign_id"] == campaign_id]
    all_asg = c[c["event_type"] == "assigned"]
    asg = all_asg.sort_values("occurred_at").drop_duplicates("customer_id")
    caveats: list[str] = []
    if not all_asg.empty and (all_asg.dropna(subset=["arm"]).groupby("customer_id")["arm"].nunique() > 1).any():
        asg_t0 = asg.assign(t0=asg["occurred_at"])[["customer_id", "arm", "randomized", "t0"]]
        return "invalid_customer_in_multiple_arms", ["A customer was assigned to more than one arm."], asg_t0, {}
    if asg.empty:
        return "no_assignment_events", ["No 'assigned' events were logged for this campaign."], asg, {}
    asg = asg.assign(t0=asg["occurred_at"])[["customer_id", "arm", "randomized", "t0"]]
    arms = asg["arm"].fillna("none")
    n_t, n_c = int((arms == treatment_arm).sum()), int((arms == control_arm).sum())
    size = {"treatment": n_t, "control": n_c, "other": int(len(asg) - n_t - n_c)}
    if n_c == 0:
        return "invalid_no_control", ["No control group: causal uplift cannot be estimated. Use a randomized holdout."], asg, size
    if not asg["randomized"].fillna(False).astype(bool).all():
        return "invalid_not_randomized", ["Assignment was not declared randomized; selection bias cannot be ruled out."], asg, size
    sent = c[c["event_type"].isin(["sent", "delivered"])]
    first_sent = sent.groupby("customer_id")["occurred_at"].min()
    joined = asg.set_index("customer_id").join(first_sent.rename("first_sent"))
    if (joined["first_sent"].notna() & (joined["first_sent"] < joined["t0"])).any() or \
            (sent["customer_id"].isin(set(asg["customer_id"])) == False).any():  # noqa: E712
        return "invalid_assignment_after_send", ["Messages were sent before/without a logged assignment."], asg, size
    ctrl_ids = set(asg.loc[arms == control_arm, "customer_id"])
    if sent["customer_id"].isin(ctrl_ids).any():
        return "invalid_control_contaminated", ["Control customers received the offer."], asg, size
    if _to_utc(as_of) < _to_utc(asg["t0"].max()) + pd.Timedelta(days=window):
        return "window_incomplete", [f"The {window}-day observation window has not finished for all customers."], asg, size
    if min(n_t, n_c) < cfg.min_arm_size:
        return "insufficient_sample", [f"Each arm needs >= {cfg.min_arm_size} customers (have {n_t}/{n_c})."], asg, size
    if expected_treatment_share is not None:
        p = stats.binomtest(n_t, n_t + n_c, expected_treatment_share).pvalue
        size["srm_p_value"] = round(float(p), 6)
        if p < cfg.srm_p_threshold:
            return "sample_ratio_mismatch", ["Arm sizes deviate from the intended split; assignment may be broken."], asg, size
    return "valid_randomized", caveats, asg, size


def estimate_uplift(store: EventStore, settings: Settings, tenant_id: str, campaign_id: str, as_of: datetime,
                    outcome_window_days: int = 14, treatment_arm: str = "treatment", control_arm: str = "control",
                    margin_rate: float | None = None, offer_cost_per_redemption: float | None = None,
                    expected_treatment_share: float | None = None, seed: int = 7) -> UpliftEstimate:
    cfg = settings.campaigns
    camp = store.campaign_df(tenant_id, as_of)
    status, caveats, asg, size = assess_design(camp, campaign_id, outcome_window_days, as_of, settings, treatment_arm,
                                               control_arm, expected_treatment_share)
    c = camp[camp["campaign_id"] == campaign_id]
    funnel = {k: int(c[c["event_type"] == k]["customer_id"].nunique())
              for k in ("assigned", "sent", "delivered", "viewed", "clicked", "redeemed")}
    funnel["note"] = "Distinct customers per stage; a send is not a view and a view is not a redemption."
    est = UpliftEstimate(campaign_id, status, size, None, None, funnel, list(caveats),
                         outcome_window_days=outcome_window_days)
    if status not in VALID:
        if not asg.empty:
            out = _outcomes(store, settings, tenant_id, asg, outcome_window_days, as_of)
            est.descriptive = {"response_rate_all_assigned": round(float(out["conv"].mean()), 4),
                               "note": "Descriptive only; not a causal estimate."}
        return est
    out = _outcomes(store, settings, tenant_id, asg, outcome_window_days, as_of)
    t = out[out["arm"] == treatment_arm]
    k = out[out["arm"] == control_arm]
    margin = margin_rate if margin_rate is not None else cfg.default_margin_rate
    if margin_rate is None:
        est.caveats.append(f"margin_rate not supplied; default {cfg.default_margin_rate:.0%} assumed.")
    if offer_cost_per_redemption is None:
        rw = store.rewards(tenant_id)
        offer = camp[(camp["campaign_id"] == campaign_id) & camp["offer_id"].notna()]["offer_id"]
        offer_cost_per_redemption = rw[offer.iloc[0]].cost_estimate if len(offer) and offer.iloc[0] in rw else 0.0
        if offer_cost_per_redemption == 0.0:
            est.caveats.append("Offer cost unknown; incremental contribution margin excludes incentive cost.")
    redeemed_ids = set(c[c["event_type"] == "redeemed"]["customer_id"])
    t_red = t.index.isin(redeemed_ids).astype(float)
    contrib_t = margin * t["rev"].to_numpy() - offer_cost_per_redemption * t_red
    contrib_k = margin * k["rev"].to_numpy()

    def boot(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
        rng = np.random.default_rng(seed)
        diffs = np.empty(cfg.bootstrap_samples)
        for i in range(cfg.bootstrap_samples):
            diffs[i] = rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()
        return float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

    ct, ck = t["conv"].to_numpy(), k["conv"].to_numpy()
    conv = boot(ct, ck)
    rev = boot(t["rev"].to_numpy(), k["rev"].to_numpy())
    cm = boot(contrib_t, contrib_k)
    res = {
        "incremental_conversion": _ci(*conv),
        "incremental_net_revenue_per_customer": _ci(*rev),
        "incremental_contribution_margin_per_customer": _ci(*cm),
        "treatment_conversion_rate": round(float(ct.mean()), 4),
        "control_conversion_rate": round(float(ck.mean()), 4),
        "analysis": "intent-to-treat (all assigned customers, regardless of delivery or view)",
        "units": "per assigned customer within the outcome window",
    }
    delivered = set(c[c["event_type"] == "delivered"]["customer_id"])
    t_del = t[t.index.isin(delivered)]
    if len(t_del) >= 30:
        res["delivered_subset_comparison"] = {
            "delivered_customers": int(len(t_del)), "delivered_conversion_rate": round(float(t_del["conv"].mean()), 4),
            "difference_vs_all_control": round(float(t_del["conv"].mean() - ck.mean()), 4),
            "caveat": "NOT randomized: who receives/opens a message is self-selected after assignment. Report beside, "
                      "never instead of, the intent-to-treat estimate."}
    est.uplift_estimate = res
    est.interval = {"metric": "incremental_conversion", "level": 0.95, "low": round(conv[1], 4), "high": round(conv[2], 4)}
    # covariate balance on the pre-period (randomization sanity check)
    warns = []
    for col in ("pre_orders", "pre_spend"):
        sd = math.sqrt((t[col].var() + k[col].var()) / 2) or 1.0
        smd = abs(t[col].mean() - k[col].mean()) / sd
        est.sample_size[f"smd_{col}"] = round(float(smd), 4)
        if smd > cfg.max_standardized_mean_diff:
            warns.append(f"Pre-period imbalance on {col} (SMD {smd:.2f}); randomization may be flawed.")
    if warns:
        est.validity_status = "valid_with_warnings"
        est.caveats += warns
    from src.evaluation.experiments import minimum_detectable_effect
    mde = minimum_detectable_effect(min(len(t), len(k)), max(float(ck.mean()), 0.01))
    est.sample_size["minimum_detectable_effect_80pct_power"] = round(mde, 4)
    if abs(conv[0]) < mde:
        est.caveats.append(f"Underpowered for effects smaller than {mde:.1%} points; a non-significant result is not proof of no effect.")
    if conv[1] <= 0 <= conv[2]:
        est.caveats.append("The 95% interval includes zero: no reliable evidence the offer changed behaviour.")
    return est


def _ci(v, lo, hi) -> dict:
    return {"value": round(v, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


def uplift_by_reward_type(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime) -> dict[str, float]:
    """Incremental-conversion estimates by reward type, only from VALID randomized campaigns."""
    camp = store.campaign_df(tenant_id, as_of)
    if camp.empty:
        return {}
    rw = store.rewards(tenant_id)
    out: dict[str, list[float]] = {}
    for cid in camp["campaign_id"].unique():
        est = estimate_uplift(store, settings, tenant_id, cid, as_of)
        if est.validity_status in VALID and est.uplift_estimate:
            offers = camp[(camp["campaign_id"] == cid) & camp["offer_id"].notna()]["offer_id"]
            if len(offers) and offers.iloc[0] in rw:
                out.setdefault(rw[offers.iloc[0]].reward_type, []).append(
                    est.uplift_estimate["incremental_conversion"]["value"])
    return {k: round(float(np.mean(v)), 4) for k, v in out.items()}


# ====================================================================== training sets
def _campaign_dataset(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime, window: int,
                      randomized_only: bool) -> pd.DataFrame:
    camp = store.campaign_df(tenant_id, as_of)
    rows = []
    for cid in camp["campaign_id"].unique():
        status, _, asg, _ = assess_design(camp, cid, window, as_of, settings)
        c = camp[camp["campaign_id"] == cid]
        if randomized_only and status not in VALID:
            continue
        a = c[c["event_type"] == "assigned"].sort_values("occurred_at").drop_duplicates("customer_id")
        if a.empty:
            continue
        t0 = a["occurred_at"].min()
        if _to_utc(as_of) < _to_utc(t0) + pd.Timedelta(days=window):
            continue
        a = a.assign(t0=a["occurred_at"])[["customer_id", "arm", "t0"]]
        out = _outcomes(store, settings, tenant_id, a, window, as_of)
        red = set(c[c["event_type"] == "redeemed"]["customer_id"])
        out["redeemed"] = out.index.isin(red).astype(int)
        sent = set(c[c["event_type"].isin(["sent", "delivered"])]["customer_id"])
        out["exposed"] = out.index.isin(sent).astype(int)
        snap = build_snapshot(store, settings, tenant_id, t0.to_pydatetime())
        f = snap.frame.reindex(out.index)
        f = f[f["n_orders_total"].notna()]
        d = f.join(out[["arm", "conv", "rev", "redeemed", "exposed"]])
        d["campaign_id"], d["randomized_ok"] = cid, status in VALID
        rows.append(d.reset_index())
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ====================================================================== response propensity (gated)
@dataclass
class ResponseModel:
    tenant_id: str
    estimator: HistGradientBoostingClassifier
    calibrator: object
    feature_names: list[str]
    metrics: dict
    version: str
    trained_on_randomized_only: bool
    trained_at: str
    gate_info: dict

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.estimator.predict_proba(frame[self.feature_names].fillna(0).to_numpy(float))[:, 1]
        return np.clip(self.calibrator.predict(raw), 0, 1)


def train_response_model(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime,
                         window: int = 14) -> tuple[ResponseModel, dict]:
    cfg = settings.campaigns
    ds = _campaign_dataset(store, settings, tenant_id, as_of, window, randomized_only=False)
    if ds.empty:
        raise InsufficientDataError("no completed campaigns with exposure data")
    ds = ds[ds["exposed"] == 1]
    gate = {"exposed": len(ds), "responders": int(ds["redeemed"].sum()),
            "required": {"exposed": cfg.min_exposed_for_propensity, "responders": cfg.min_responders_for_propensity}}
    if len(ds) < cfg.min_exposed_for_propensity or ds["redeemed"].sum() < cfg.min_responders_for_propensity:
        raise InsufficientDataError(f"response-propensity data gate not met: {gate}")
    ds = ds.sort_values("t0" if "t0" in ds else "campaign_id")
    rng = np.random.default_rng(11)
    idx = rng.permutation(len(ds))
    n_tr, n_va = int(len(ds) * 0.6), int(len(ds) * 0.2)
    tr, va, te = ds.iloc[idx[:n_tr]], ds.iloc[idx[n_tr:n_tr + n_va]], ds.iloc[idx[n_tr + n_va:]]
    est = HistGradientBoostingClassifier(learning_rate=0.05, max_depth=3, max_iter=120, min_samples_leaf=30,
                                         l2_regularization=1.0, random_state=42)
    feats = list(CHURN_FEATURES)
    est.fit(tr[feats].fillna(0).to_numpy(float), tr["redeemed"].to_numpy())
    raw_va = est.predict_proba(va[feats].fillna(0).to_numpy(float))[:, 1]
    cal = _fit_calibrator(raw_va, va["redeemed"].to_numpy())
    model = ResponseModel(tenant_id, est, cal, feats, {}, f"response_hgb_{datetime.now(timezone.utc):%Y%m%d%H%M}",
                          bool(ds["randomized_ok"].all()), datetime.now(timezone.utc).isoformat(), gate)
    rep = {"test": classification_report(te["redeemed"], model.predict(te)),
           "gate": gate, "trained_on_randomized_only": model.trained_on_randomized_only,
           "selection_bias_note": None if model.trained_on_randomized_only else
           "Trained only on customers who were exposed under non-randomized targeting: scores describe who responded "
           "among those targeted, not who would respond if targeted. Do not interpret as uplift."}
    model.metrics = rep
    return model, rep


# ====================================================================== uplift model (T-learner, gated)
@dataclass
class UpliftModel:
    tenant_id: str
    model_t: HistGradientBoostingClassifier
    model_c: HistGradientBoostingClassifier
    feature_names: list[str]
    q_medium: float
    q_high: float
    metrics: dict
    valid: bool
    version: str
    trained_at: str

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        X = frame[self.feature_names].fillna(0).to_numpy(float)
        return self.model_t.predict_proba(X)[:, 1] - self.model_c.predict_proba(X)[:, 1]

    def band(self, s: float) -> str:
        return "negative" if s < 0 else "low" if s < self.q_medium else "medium" if s < self.q_high else "high"


def train_uplift_model(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime,
                       window: int = 14) -> tuple[UpliftModel, dict]:
    cfg = settings.campaigns
    ds = _campaign_dataset(store, settings, tenant_id, as_of, window, randomized_only=True)
    if ds.empty:
        raise InsufficientDataError("no valid randomized campaigns available for uplift modelling")
    n_t, n_c = int((ds["arm"] == "treatment").sum()), int((ds["arm"] == "control").sum())
    gate = {"treatment": n_t, "control": n_c, "required_each": cfg.uplift_min_arm_size}
    if min(n_t, n_c) < cfg.uplift_min_arm_size:
        raise InsufficientDataError(f"uplift data gate not met (needs randomized holdout): {gate}")
    rng = np.random.default_rng(23)
    mask = rng.random(len(ds)) < 0.7
    tr, te = ds[mask], ds[~mask]
    feats = list(CHURN_FEATURES)

    def fit(sub):
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_depth=3, max_iter=80, min_samples_leaf=30,
                                           l2_regularization=2.0, random_state=42)
        m.fit(sub[feats].fillna(0).to_numpy(float), sub["conv"].to_numpy())
        return m

    mt, mc = fit(tr[tr["arm"] == "treatment"]), fit(tr[tr["arm"] == "control"])
    model = UpliftModel(tenant_id, mt, mc, feats, 0.0, 0.0, {}, False, "", "")
    s_te = model.score(te)
    model.q_medium, model.q_high = float(np.quantile(s_te, 0.5)), float(np.quantile(s_te, 0.8))
    tt = (te["arm"] == "treatment").astype(int).to_numpy()
    q = qini_auc(te["conv"].to_numpy(), tt, s_te)
    order = np.argsort(-s_te)
    third = max(len(order) // 3, 1)

    def obs_uplift(ix):
        d = te.iloc[ix]
        a, b = d[d["arm"] == "treatment"]["conv"], d[d["arm"] == "control"]["conv"]
        return float(a.mean() - b.mean()) if len(a) and len(b) else float("nan")

    top, bottom = obs_uplift(order[:third]), obs_uplift(order[-third:])
    model.valid = bool(q > 0 and (top - bottom) >= cfg.uplift_min_top_bottom_gap)
    model.version = f"uplift_tlearner_{datetime.now(timezone.utc):%Y%m%d%H%M}"
    model.trained_at = datetime.now(timezone.utc).isoformat()
    rep = {"qini_auc": round(q, 5), "observed_uplift_top_third": round(top, 4),
           "observed_uplift_bottom_third": round(bottom, 4), "holdout_rows": int(len(te)), "gate": gate,
           "valid_for_serving": model.valid,
           "note": "Targeting by this model is only justified if top-third uplift exceeds bottom-third on holdout."}
    model.metrics = rep
    return model, rep
