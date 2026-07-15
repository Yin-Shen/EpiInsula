"""Canonical metrics. The deviation metric is the single承重 headline.

deviation_pearson(pred, y, m0) = pearson(pred - m0, y - m0)   (per cell, NaN-guarded)
m0_pearson(m0, y)             = pearson(m0, y)                 (the inflation quantity)

All functions mask to finite pairs and return float('nan') when fewer than 3 finite
points or zero variance — never raise, never silently fabricate a correlation.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr

HEADLINE_METRIC = "deviation_pearson"
FDR_ALPHA = 0.05
CLEAR_MARGIN_POINT = 0.10
CLEAR_MARGIN_CI_LOWER = 0.05


def _finite_pair(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    m = np.isfinite(a) & np.isfinite(b)
    return a[m], b[m]


def pearson(a, b) -> float:
    a, b = _finite_pair(a, b)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(pearsonr(a, b).statistic)


def spearman(a, b) -> float:
    a, b = _finite_pair(a, b)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def deviation_pearson(pred, y, m0) -> float:
    """Headline metric: correlation of predicted deviation vs true deviation from M0."""
    pred = np.asarray(pred, np.float64)
    y = np.asarray(y, np.float64)
    m0 = np.asarray(m0, np.float64)
    return pearson(pred - m0, y - m0)


def m0_pearson(m0, y) -> float:
    """Inflation quantity: how high pooled IS Pearson looks from the consensus alone."""
    return pearson(m0, y)


def deviation_floor(m0, y) -> float:
    """Honest parameter-free floor on the deviation metric.

    A predictor that is merely affine in M0 (pred = a*M0 + b) carries NO cell-specific
    information, yet attains deviation = |corr(M0, y - M0)| via regression-to-the-mean
    geometry. This is the trivial floor the consensus M0 itself induces on the deviation
    metric. A model "beats the parameter-free consensus M0" only if its deviation exceeds
    this floor with a clear margin.
    """
    m0 = np.asarray(m0, np.float64)
    y = np.asarray(y, np.float64)
    r = pearson(m0, y - m0)
    return float("nan") if not np.isfinite(r) else abs(r)


def deviation_gain(pred, y, m0) -> float:
    """Honest skill = deviation_pearson - deviation_floor (>0 means genuine cell-specific
    deviation signal beyond the M0/regression-to-mean direction)."""
    d = deviation_pearson(pred, y, m0)
    f = deviation_floor(m0, y)
    if not (np.isfinite(d) and np.isfinite(f)):
        return float("nan")
    return d - f


def partial_deviation(pred, y, m0) -> float:
    """Cleanest cell-specific skill: partial correlation of predicted deviation (pred-M0)
    with true deviation (y-M0), controlling for M0. Removes the regression-to-mean
    artifact directly. Sign-agrees with deviation_gain."""
    u = np.asarray(pred, np.float64) - np.asarray(m0, np.float64)
    v = np.asarray(y, np.float64) - np.asarray(m0, np.float64)
    m = np.asarray(m0, np.float64)
    r_uv = pearson(u, v)
    r_um = pearson(u, m)
    r_vm = pearson(v, m)
    denom = np.sqrt(max((1 - r_um ** 2) * (1 - r_vm ** 2), 0.0))
    if not np.isfinite(r_uv) or denom == 0:
        return float("nan")
    return float((r_uv - r_um * r_vm) / denom)


def core_metrics(pred, y, m0) -> dict[str, float]:
    """Full per-cell metric bundle on a single cell's bins (raw IS space)."""
    pred = np.asarray(pred, np.float64)
    y = np.asarray(y, np.float64)
    m0 = np.asarray(m0, np.float64)
    return {
        "pearson": pearson(pred, y),
        "spearman": spearman(pred, y),
        "m0_pearson": m0_pearson(m0, y),
        "deviation_pearson": deviation_pearson(pred, y, m0),
        "deviation_floor": deviation_floor(m0, y),
        "deviation_gain": deviation_gain(pred, y, m0),
        "partial_deviation": partial_deviation(pred, y, m0),
        "deviation_spearman": spearman(pred - m0, y - m0),
        "mse": float(np.mean((pred - y) ** 2)) if pred.size else float("nan"),
        "n_samples": int(pred.size),
    }


def passes_broad_m0_beat(
    deviation: float,
    ci_lower: float,
    fdr: float,
    point_margin: float = CLEAR_MARGIN_POINT,
    ci_margin: float = CLEAR_MARGIN_CI_LOWER,
    alpha: float = FDR_ALPHA,
) -> bool:
    """Locked per-cell acceptance rule for a clear, significant M0 beat.

    M0 predicts zero deviation by construction.  Diagnostics such as
    ``partial_deviation`` and the affine-M0 floor are deliberately excluded.
    """
    values = np.asarray([deviation, ci_lower, fdr], np.float64)
    if not np.isfinite(values).all():
        return False
    return bool(deviation >= point_margin and ci_lower >= ci_margin and fdr < alpha)
