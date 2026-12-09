"""Churn / inactivity propensity (spec 5.2).

Label: for customers active at observation date t (>=1 completed order in the active look-back), 1 if NO
completed order falls in (t, t + H]. Splits are chronological with an embargo >= H. A days-since-last-visit
baseline is always trained and the classifier only ships if it beats the baseline on the validation split.
Probabilities are calibrated (Platt or isotonic) on validation data.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.common.config import ChurnConfig, Settings
from src.common.types import REASON_TEXT, Confidence, InsufficientDataError, RiskBand
from src.evaluation.leakage import assert_labels_after_observation, assert_time_split_valid
from src.evaluation.metrics import classification_report
from src.features.compute import CHURN_FEATURES, build_snapshot, visit_orders
from src.ingestion.store import EventStore

log = logging.getLogger(__name__)
BASELINE_FEATURES = ["days_since_last_completed_order"]


# ------------------------------------------------------------------ calibration
class PlattCalibrator:
    def __init__(self) -> None:
        self.lr = LogisticRegression(C=1e6, max_iter=1000)

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p, y):
        self.lr.fit(self._logit(p), y)
        return self

    def predict(self, p):
        return self.lr.predict_proba(self._logit(p))[:, 1]


class IsotonicCalibrator:
    def __init__(self) -> None:
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)

    def fit(self, p, y):
        self.iso.fit(np.asarray(p, float), np.asarray(y, float))
        return self

    def predict(self, p):
        return self.iso.predict(np.asarray(p, float))


@dataclass
class ChurnModel:
    tenant_id: str
    horizon_days: int
    kind: str                      # "baseline_rule" | "hgb"
    estimator: object
    calibrator: object
    feature_names: list[str]
    metrics: dict
    reference_stats: dict          # feature -> {"edges": [...], "expected": [...]} for drift monitoring
    trained_at: str
    version: str
    data_window: dict
    gate_info: dict = field(default_factory=dict)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        X = frame[self.feature_names].fillna(0.0).to_numpy(float)
        if self.kind == "baseline_rule":
            raw = X[:, 0]
        else:
            raw = self.estimator.predict_proba(X)[:, 1]
        return np.clip(self.calibrator.predict(raw), 0.0, 1.0)


# ------------------------------------------------------------------ dataset
def observation_dates(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime, horizon: int) -> list[datetime]:
    done = store.orders_df(tenant_id, as_of)
    if done.empty:
        return []
    first = done["completed_at"].min().to_pydatetime()
    start = first + timedelta(days=60)                     # need some history behind the first observation
    end = as_of - timedelta(days=horizon)                  # label window must be fully observed
    step = timedelta(days=settings.churn.observation_step_days)
    out, t = [], start
    while t <= end:
        out.append(t)
        t += step
    return out


def make_labeled_dataset(store: EventStore, settings: Settings, tenant_id: str, obs_dates: list[datetime],
                         horizon: int, outlet_id: str | None = None) -> pd.DataFrame:
    rows = []
    for t in obs_dates:
        snap = build_snapshot(store, settings, tenant_id, t, outlet_id)
        f = snap.frame
        if f.empty:
            continue
        f = f[(f["days_since_last_completed_order"] <= settings.features.active_lookback_days)
              & (f["n_orders_total"] >= 1)].copy()
        if f.empty:
            continue
        end = t + timedelta(days=horizon)
        future = visit_orders(store, settings, tenant_id, end, outlet_id)
        future = future[future["completed_at"] > pd.Timestamp(t)]
        returned = set(future["customer_id"])
        f["label"] = (~f.index.isin(returned)).astype(int)
        f["obs_date"] = pd.Timestamp(t)
        f["label_window_end"] = pd.Timestamp(end)
        # subgroup attributes for fairness / stability reporting (not model inputs)
        f["grp_channel"] = np.where(f["delivery_share"] >= 0.5, "delivery_heavy", "in_person")
        f["grp_tenure"] = pd.cut(f["tenure_days"], [-1, 90, 180, 1e9], labels=["<90d", "90-180d", ">180d"]).astype(str)
        f["grp_cadence"] = np.where(f["visit_gap_mean"].isna(), "unknown_cadence",
                                    np.where(f["visit_gap_mean"] > horizon, "slow_cadence", "fast_cadence"))
        prim = _primary_outlet(store, tenant_id, t)
        f["grp_outlet"] = f.index.map(prim).fillna("unknown")
        rows.append(f.reset_index())
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _primary_outlet(store: EventStore, tenant_id: str, as_of: datetime) -> pd.Series:
    o = store.orders_df(tenant_id, as_of).dropna(subset=["customer_id"])
    if o.empty:
        return pd.Series(dtype=object)
    return o.groupby("customer_id")["outlet_id"].agg(lambda s: s.value_counts().index[0])


def time_split(ds: pd.DataFrame, horizon: int, embargo_days: int | None = None,
               fractions: tuple[float, float] = (0.6, 0.2)) -> tuple[pd.Series, pd.Series, pd.Series]:
    embargo = embargo_days if embargo_days is not None else horizon
    dates = sorted(ds["obs_date"].unique())
    n = len(dates)
    if n < 6:
        raise InsufficientDataError(f"only {n} observation dates; need at least 6 for a chronological split")
    train_end = dates[int(n * fractions[0]) - 1]
    val_start = next((d for d in dates if (d - train_end).days >= embargo), None)
    val_end = dates[min(int(n * (fractions[0] + fractions[1])) - 1, n - 1)]
    test_start = next((d for d in dates if (d - val_end).days >= embargo), None)
    if val_start is None or test_start is None or val_start > val_end:
        raise InsufficientDataError("not enough observation dates to honour the label-horizon embargo between splits")
    tr = ds["obs_date"] <= train_end
    va = (ds["obs_date"] >= val_start) & (ds["obs_date"] <= val_end)
    te = ds["obs_date"] >= test_start
    return tr, va, te


# ------------------------------------------------------------------ training
def _reference_stats(df: pd.DataFrame, features: list[str], bins: int = 10) -> dict:
    ref = {}
    for c in features:
        v = df[c].dropna().to_numpy(float)
        if len(v) < 20 or np.unique(v).size < 3:
            continue
        edges = np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(v, bins=edges)
        ref[c] = {"edges": [float(e) for e in edges], "expected": (counts / counts.sum()).tolist()}
    return ref


def _fit_calibrator(raw_val: np.ndarray, y_val: np.ndarray):
    return (IsotonicCalibrator() if len(y_val) >= 1000 and y_val.sum() >= 100 else PlattCalibrator()).fit(raw_val, y_val)


def train_churn(store: EventStore, settings: Settings, tenant_id: str, as_of: datetime, horizon: int | None = None,
                outlet_id: str | None = None, version: str | None = None) -> tuple[ChurnModel, dict, pd.DataFrame]:
    """Returns (model, training_report, test_frame_with_scores). Raises InsufficientDataError when gates fail."""
    cfg: ChurnConfig = settings.churn
    horizon = horizon or cfg.default_horizon_days
    dates = observation_dates(store, settings, tenant_id, as_of, horizon)
    ds = make_labeled_dataset(store, settings, tenant_id, dates, horizon, outlet_id)
    if ds.empty:
        raise InsufficientDataError("no labelled observations could be generated")
    assert_labels_after_observation(ds, horizon)
    pos, neg = int(ds["label"].sum()), int((1 - ds["label"]).sum())
    gate = {"rows": len(ds), "positives": pos, "negatives": neg,
            "required": {"rows": cfg.min_train_rows, "positives": cfg.min_positives, "negatives": cfg.min_negatives}}
    if len(ds) < cfg.min_train_rows or pos < cfg.min_positives or neg < cfg.min_negatives:
        raise InsufficientDataError(f"churn data gate not met: {gate}")
    tr, va, te = time_split(ds, horizon, cfg.embargo_days)
    assert_time_split_valid(ds.loc[tr, "obs_date"], ds.loc[va, "obs_date"], ds.loc[te, "obs_date"],
                            cfg.embargo_days if cfg.embargo_days is not None else horizon)
    for name, m in (("train", tr), ("val", va), ("test", te)):
        yy = ds.loc[m, "label"]
        if yy.nunique() < 2:
            raise InsufficientDataError(f"{name} split has a single class; cannot train/evaluate honestly")

    y_tr, y_va, y_te = (ds.loc[m, "label"].to_numpy() for m in (tr, va, te))
    feats = [c for c in CHURN_FEATURES]

    # --- baseline: days-since-last-visit rule, calibrated
    Xb = lambda m: ds.loc[m, BASELINE_FEATURES].fillna(0).to_numpy(float)  # noqa: E731
    cal_b = PlattCalibrator().fit(_scale_days(Xb(va)[:, 0]), y_va)
    base = ChurnModel(tenant_id, horizon, "baseline_rule", None, _ScaledCal(cal_b), BASELINE_FEATURES, {}, {},
                      "", "", {})
    p_b_va, p_b_te = base.predict_proba(ds.loc[va]), base.predict_proba(ds.loc[te])

    # --- classifier: small, deterministic hyper-parameter search on validation PR-AUC
    from sklearn.metrics import average_precision_score
    best, best_score = None, -1.0
    for lr, depth, iters in [(0.05, 3, 150), (0.05, 5, 150), (0.1, 3, 100), (0.1, 4, 100)]:
        est = HistGradientBoostingClassifier(learning_rate=lr, max_depth=depth, max_iter=iters, l2_regularization=1.0,
                                             min_samples_leaf=40, random_state=42)
        est.fit(ds.loc[tr, feats].fillna(0).to_numpy(float), y_tr)
        raw_va = est.predict_proba(ds.loc[va, feats].fillna(0).to_numpy(float))[:, 1]
        sc = average_precision_score(y_va, raw_va)
        if sc > best_score:
            best, best_score, best_params = est, sc, {"learning_rate": lr, "max_depth": depth, "max_iter": iters}
    raw_va = best.predict_proba(ds.loc[va, feats].fillna(0).to_numpy(float))[:, 1]
    cal = _fit_calibrator(raw_va, y_va)
    clf = ChurnModel(tenant_id, horizon, "hgb", best, cal, feats, {}, {}, "", "", {})
    p_c_va, p_c_te = clf.predict_proba(ds.loc[va]), clf.predict_proba(ds.loc[te])

    rep_b_va, rep_c_va = classification_report(y_va, p_b_va), classification_report(y_va, p_c_va)
    improvement = (rep_c_va["pr_auc"] or 0) - (rep_b_va["pr_auc"] or 0)
    use_clf = improvement >= cfg.min_improvement_over_baseline and (rep_c_va["brier"] or 1) <= (rep_b_va["brier"] or 1) + 0.005
    chosen, p_te = (clf, p_c_te) if use_clf else (base, p_b_te)

    now = datetime.now(timezone.utc)
    ver = version or f"churn_{'hgb' if use_clf else 'rule'}_{now:%Y%m%d%H%M}"
    chosen.version = ver
    chosen.trained_at = now.isoformat()
    chosen.reference_stats = _reference_stats(ds.loc[tr], feats)
    chosen.data_window = {"first_obs": str(ds["obs_date"].min()), "last_obs": str(ds["obs_date"].max()),
                          "as_of": as_of.isoformat(), "horizon_days": horizon,
                          "train_rows": int(tr.sum()), "val_rows": int(va.sum()), "test_rows": int(te.sum())}
    chosen.gate_info = gate
    report = {
        "selected": "hgb" if use_clf else "baseline_rule",
        "selection_basis": "validation PR-AUC gain >= min_improvement_over_baseline and Brier not worse",
        "validation_improvement_pr_auc": round(improvement, 4),
        "hyperparameters": best_params if use_clf else None,
        "baseline_validation": rep_b_va, "classifier_validation": rep_c_va,
        "baseline_test": classification_report(y_te, p_b_te), "classifier_test": classification_report(y_te, p_c_te),
        "chosen_test": classification_report(y_te, p_te),
        "calibrator": type(chosen.calibrator).__name__ if not isinstance(chosen.calibrator, _ScaledCal)
        else type(chosen.calibrator.inner).__name__,
        "gate": gate, "data_window": chosen.data_window,
    }
    chosen.metrics = report
    test_frame = ds.loc[te].copy()
    test_frame["p"] = p_te
    return chosen, report, test_frame


def _scale_days(x):
    """Days since last order -> pseudo-probability in (0,1) so the Platt calibrator can be reused."""
    return np.clip(np.asarray(x, float) / 365.0, 1e-4, 1 - 1e-4)


class _ScaledCal:
    """Baseline calibrator: days -> pseudo-probability (days/365) -> Platt."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def predict(self, raw):
        return self.inner.predict(_scale_days(raw))


# ------------------------------------------------------------------ serving
@dataclass
class ChurnResult:
    customer_id: str
    status: str
    risk_probability: Optional[float]
    risk_band: Optional[str]
    horizon_days: int
    reason_codes: list[str]
    confidence: str
    model_version: str
    calibrated: bool
    note: Optional[str] = None


def risk_band(p: float, cfg: ChurnConfig) -> str:
    return RiskBand.high.value if p >= cfg.band_high_min else RiskBand.medium.value if p >= cfg.band_medium_min \
        else RiskBand.low.value


def explain(row: pd.Series, k: int = 3) -> list[str]:
    sig: list[tuple[str, float]] = []
    if row["visit_interval_deviation"] > 1.0:
        sig.append(("VISIT_GAP_ABOVE_BASELINE", float(row["visit_interval_deviation"])))
    if row["order_frequency_trend"] < -0.3:
        sig.append(("ORDER_FREQUENCY_DECLINING", float(-row["order_frequency_trend"]) * 3))
    if row["spend_trend"] < -0.3:
        sig.append(("SPEND_DECLINING", float(-row["spend_trend"]) * 2))
    if row["days_since_last_completed_order"] > 90:
        sig.append(("LONG_INACTIVITY", float(row["days_since_last_completed_order"]) / 90 * 2))
    if row["discount_share"] >= 0.5 and row["n_orders_total"] >= 3:
        sig.append(("DISCOUNT_DEPENDENT", float(row["discount_share"]) * 1.5))
    if row["loyalty_events_180d"] >= 3 and row["reward_redemptions_180d"] == 0:
        sig.append(("LOW_REWARD_ENGAGEMENT", 0.8))
    if row["campaigns_received_90d"] >= 1 and row["campaign_redemptions_90d"] == 0:
        sig.append(("NO_RECENT_CAMPAIGN_RESPONSE", 0.7))
    if row["n_orders_total"] < 3:
        sig.append(("LIMITED_HISTORY", 0.5))
    sig.sort(key=lambda x: -x[1])
    return [c for c, _ in sig[:k]]


def _confidence(row: pd.Series, model: ChurnModel | None) -> str:
    if model is None or model.kind == "baseline_rule":
        return Confidence.low.value
    n = row["n_orders_total"]
    auc = (model.metrics.get("chosen_test") or {}).get("roc_auc") or 0
    level = 2 if n >= 8 else 1 if n >= 4 else 0
    if auc < 0.6:
        level = min(level, 1)
    return [Confidence.low, Confidence.medium, Confidence.high][level].value


def score_churn(frame: pd.DataFrame, customer_ids: list[str], horizon: int, model: ChurnModel | None,
                cfg: ChurnConfig) -> list[ChurnResult]:
    results: list[ChurnResult] = []
    present = [c for c in customer_ids if c in frame.index]
    probs: dict[str, float] = {}
    if model is not None and present:
        p = model.predict_proba(frame.loc[present])
        probs = dict(zip(present, p))
    for cid in customer_ids:
        if cid not in frame.index or frame.loc[cid, "n_orders_total"] < cfg.min_orders_to_score:
            results.append(ChurnResult(cid, "insufficient_data", None, None, horizon, ["LIMITED_HISTORY"], "low",
                                       model.version if model else "none", False,
                                       "Fewer completed orders than needed to score; no score was manufactured."))
            continue
        row = frame.loc[cid]
        reasons = explain(row)
        if model is None:
            gap = max(float(row["visit_gap_mean"]) if pd.notna(row["visit_gap_mean"]) else 14.0, 7.0)
            ratio = float(row["days_since_last_completed_order"]) / gap
            band = "high" if ratio >= 3 else "medium" if ratio >= 1.5 else "low"
            results.append(ChurnResult(cid, "ok", None, band, horizon, ["UNCALIBRATED_RULE_BASELINE"] + reasons[:2],
                                       "low", "rule_baseline_1.0.0", False,
                                       "No trained model for this horizon; band from days-since-last-visit vs the "
                                       "customer's own visit gap. Not a probability."))
            continue
        p = float(probs[cid])
        results.append(ChurnResult(cid, "ok", round(p, 4), risk_band(p, cfg), horizon, reasons,
                                   _confidence(row, model), model.version, True))
    return results
