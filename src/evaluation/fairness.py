"""Subgroup performance, score stability, segment stability and shadow comparison (spec 7.4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation.metrics import classification_report


def psi_from_samples(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / max(len(actual), 1)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def subgroup_report(df: pd.DataFrame, label_col: str = "label", score_col: str = "p",
                    group_cols: tuple[str, ...] = ("grp_outlet", "grp_channel", "grp_tenure", "grp_cadence"),
                    min_n: int = 100, max_auc_gap: float = 0.10, max_calib_gap: float = 0.10) -> dict:
    overall = classification_report(df[label_col], df[score_col])
    out = {"overall": overall, "groups": [], "flags": []}
    for col in group_cols:
        if col not in df:
            continue
        for val, g in df.groupby(col):
            if len(g) < min_n or g[label_col].nunique() < 2:
                out["groups"].append({"dimension": col, "group": str(val), "n": int(len(g)),
                                      "status": "insufficient_n"})
                continue
            rep = classification_report(g[label_col], g[score_col])
            rep.update({"dimension": col, "group": str(val), "status": "ok",
                        "mean_predicted": round(float(g[score_col].mean()), 4)})
            calib_gap = abs(rep["mean_predicted"] - (rep["base_rate"] or 0))
            auc_gap = (overall["roc_auc"] or 0) - (rep["roc_auc"] or 0)
            rep["calibration_gap"] = round(calib_gap, 4)
            if auc_gap > max_auc_gap:
                out["flags"].append(f"{col}={val}: ROC-AUC {auc_gap:.2f} below overall")
            if calib_gap > max_calib_gap:
                out["flags"].append(f"{col}={val}: mean prediction off by {calib_gap:.2f} from observed rate")
            out["groups"].append(rep)
    return out


def score_stability(p_a: np.ndarray, p_b: np.ndarray) -> dict:
    return {"psi": round(psi_from_samples(np.asarray(p_a), np.asarray(p_b)), 4),
            "ks_statistic": round(float(stats.ks_2samp(p_a, p_b).statistic), 4),
            "mean_a": round(float(np.mean(p_a)), 4), "mean_b": round(float(np.mean(p_b)), 4)}


def segment_stability(prev: dict[str, str], new: dict[str, str]) -> dict:
    common = set(prev) & set(new)
    if not common:
        return {"n": 0, "changed_share": None, "transitions": {}}
    trans: dict[str, int] = {}
    changed = 0
    for c in common:
        if prev[c] != new[c]:
            changed += 1
            k = f"{prev[c]} -> {new[c]}"
            trans[k] = trans.get(k, 0) + 1
    return {"n": len(common), "changed_share": round(changed / len(common), 4),
            "transitions": dict(sorted(trans.items(), key=lambda x: -x[1])[:15])}


def shadow_compare(prod_scores: np.ndarray, cand_scores: np.ndarray, band_fn=None,
                   min_spearman: float = 0.85, max_band_change: float = 0.25, max_psi: float = 0.25) -> dict:
    prod, cand = np.asarray(prod_scores, float), np.asarray(cand_scores, float)
    rho = float(stats.spearmanr(prod, cand).statistic) if len(prod) > 2 else 1.0
    res = {"n": int(len(prod)), "spearman": round(rho, 4),
           "mean_abs_diff": round(float(np.mean(np.abs(prod - cand))), 4),
           "score_psi": round(psi_from_samples(prod, cand), 4)}
    if band_fn is not None:
        res["band_change_share"] = round(float(np.mean([band_fn(a) != band_fn(b) for a, b in zip(prod, cand)])), 4)
    res["passes"] = bool(rho >= min_spearman and res["score_psi"] <= max_psi
                         and res.get("band_change_share", 0) <= max_band_change)
    return res
