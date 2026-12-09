"""Offline metrics: discrimination, calibration, ranking lift, uplift curves."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def safe_auc(y, p) -> float | None:
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None


def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_table(y, p, bins: int = 10) -> list[dict]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(m.sum()),
                        "mean_predicted": round(float(p[m].mean()), 4), "observed_rate": round(float(y[m].mean()), 4)})
    return out


def lift_at_k(y, p, k: float = 0.1) -> float | None:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.mean() == 0 or len(y) == 0:
        return None
    n = max(1, int(len(y) * k))
    top = np.argsort(-p)[:n]
    return float(y[top].mean() / y.mean())


def classification_report(y, p) -> dict:
    y = np.asarray(y)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {
        "n": int(len(y)),
        "base_rate": round(float(y.mean()), 4) if len(y) else None,
        "roc_auc": _r(safe_auc(y, p)),
        "pr_auc": _r(float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None),
        "brier": _r(float(brier_score_loss(y, p))) if len(y) else None,
        "log_loss": _r(float(log_loss(y, p, labels=[0, 1]))) if len(y) else None,
        "ece": _r(expected_calibration_error(y, p)) if len(y) else None,
        "lift_top_decile": _r(lift_at_k(y, p, 0.1)),
    }


def qini_auc(y, treat, score) -> float:
    """Normalised area between the uplift curve and the random-targeting line (higher = better targeting)."""
    y, treat, score = (np.asarray(a) for a in (y, treat, score))
    order = np.argsort(-score)
    y, treat = y[order], treat[order]
    n = len(y)
    ct = np.cumsum(treat)
    cc = np.cumsum(1 - treat)
    yt = np.cumsum(y * treat)
    yc = np.cumsum(y * (1 - treat))
    with np.errstate(divide="ignore", invalid="ignore"):
        qini = yt - yc * np.where(cc > 0, ct / np.maximum(cc, 1), 0)
    qini = np.nan_to_num(qini)
    random_line = np.linspace(0, qini[-1], n)
    return float(np.trapezoid(qini - random_line) / n)


def _r(x):
    return None if x is None else round(float(x), 4)
