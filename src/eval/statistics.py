from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import pearsonr, spearmanr, wilcoxon


@dataclass(frozen=True)
class MetricSummary:
    pearson: float
    spearman: float
    mse: float
    mae: float


def regression_metrics(pred: np.ndarray, target: np.ndarray) -> MetricSummary:
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    mask = np.isfinite(p) & np.isfinite(t)
    p = p[mask]
    t = t[mask]
    if p.size < 3:
        raise ValueError("need at least three finite pairs")
    pearson = float(pearsonr(p, t).statistic) if np.std(p) > 0 and np.std(t) > 0 else 0.0
    spearman = float(spearmanr(p, t).statistic) if np.std(p) > 0 and np.std(t) > 0 else 0.0
    return MetricSummary(
        pearson=pearson,
        spearman=spearman,
        mse=float(np.mean((p - t) ** 2)),
        mae=float(np.mean(np.abs(p - t))),
    )


def bootstrap_pearson_ci(pred: np.ndarray, target: np.ndarray, n_boot: int = 1000, seed: int = 13) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    mask = np.isfinite(p) & np.isfinite(t)
    p = p[mask]
    t = t[mask]
    if p.size < 3:
        raise ValueError("need at least three finite pairs")
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, p.size, size=p.size)
        pi = p[idx]
        ti = t[idx]
        if np.std(pi) > 0 and np.std(ti) > 0:
            vals.append(float(pearsonr(pi, ti).statistic))
    if not vals:
        raise ValueError("bootstrap produced no valid correlations")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        raise ValueError("need at least three finite paired values")
    return float(wilcoxon(x[mask], y[mask]).pvalue)
