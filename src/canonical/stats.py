"""Canonical statistics: AR(1) n_eff, Fisher CI, block-bootstrap, BH-FDR.

Block-bootstrap uses contiguous blocks containing AT LEAST ``block_size`` ordered bins.
Blocks never span a chromosome.  A chromosome tail is distributed across that
chromosome's blocks instead of being emitted as an invalid short block.
"""
from __future__ import annotations

import numpy as np


def ar1_neff(x) -> float:
    """Effective sample size under an AR(1) model (spatial-autocorrelation correction)."""
    x = np.asarray(x, np.float64)
    x = x - x.mean() if x.size else x
    if x.size < 3 or x.std() == 0:
        return float(x.size)
    r = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    r = min(max(r, 0.0), 0.999)
    return float(x.size * (1 - r) / (1 + r))


def ar1_neff_by_chrom(chrom, x) -> float:
    """Sum chromosome-specific AR(1) effective sample sizes."""
    chrom = np.asarray(chrom)
    x = np.asarray(x, np.float64)
    if chrom.shape != x.shape:
        raise ValueError(f"shape mismatch {chrom.shape} vs {x.shape}")
    return float(sum(ar1_neff(x[chrom == c]) for c in np.unique(chrom)))


def fisher_ci(r: float, n: float) -> tuple[float, float]:
    """Fisher z 95% CI for a correlation r given (effective) sample size n."""
    if n <= 3 or abs(r) >= 1 or not np.isfinite(r):
        return (float("nan"), float("nan"))
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    return (float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se)))


def build_blocks(chrom, pos, block_size: int = 50) -> list[np.ndarray]:
    """Partition rows into chromosome-local contiguous blocks of at least ``block_size`` bins.

    Rows are ordered by ``(chrom, pos)``.  For a chromosome with ``n`` rows, the number
    of blocks is ``floor(n / block_size)`` and the remainder is distributed across
    those blocks.  Thus every row is used exactly once and every block has at least
    ``block_size`` rows.  A chromosome with fewer rows cannot satisfy the contract and
    raises instead of silently creating a short block.
    """
    chrom = np.asarray(chrom)
    pos = np.asarray(pos)
    if chrom.shape != pos.shape:
        raise ValueError(f"shape mismatch {chrom.shape} vs {pos.shape}")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    n = chrom.shape[0]
    if n == 0:
        return []
    order = np.lexsort((pos, chrom))
    out: list[np.ndarray] = []
    ordered_chrom = chrom[order]
    for c in np.unique(ordered_chrom):
        idx = order[ordered_chrom == c]
        nc = int(idx.size)
        n_blocks = nc // int(block_size)
        if n_blocks == 0:
            raise ValueError(
                f"chromosome {c!r} has {nc} rows, fewer than minimum block_size={block_size}"
            )
        base, remainder = divmod(nc, n_blocks)
        start = 0
        for block_i in range(n_blocks):
            size = base + (1 if block_i < remainder else 0)
            block = np.asarray(idx[start:start + size], dtype=np.int64)
            if block.size < block_size:
                raise AssertionError("internal error: emitted a short bootstrap block")
            out.append(block)
            start += size
        if start != nc:
            raise AssertionError("internal error: chromosome rows were not fully partitioned")
    return out


def block_bootstrap_stat(stat_fn, chrom, pos, B: int = 2000, block_size: int = 50,
                         seed: int = 0) -> dict:
    """Block-bootstrap a statistic. stat_fn(idx)->float receives resampled row indices.

    Returns mean, percentile 95% CI, and a finite one-sided Monte Carlo p-value
    ``(1 + count(stat <= 0)) / (B + 1)`` for H0: statistic <= 0.  The plus-one
    correction prevents impossible zero p-values from a finite bootstrap.
    """
    if B < 1:
        raise ValueError("B must be positive")
    blocks = build_blocks(chrom, pos, block_size)
    nb = len(blocks)
    point = float(stat_fn(np.arange(np.asarray(chrom).shape[0])))
    if nb == 0:
        return {"point": point, "mean": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan"), "p_gt0": float("nan"), "n_blocks": 0, "B": B}
    rng = np.random.default_rng(seed)
    stats = np.empty(B, np.float64)
    for b in range(B):
        pick = rng.integers(0, nb, nb)
        idx = np.concatenate([blocks[k] for k in pick])
        stats[b] = stat_fn(idx)
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return {"point": point, "mean": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan"), "p_gt0": float("nan"), "n_blocks": nb, "B": B}
    return {
        "point": point,
        "mean": float(stats.mean()),
        "ci_lo": float(np.percentile(stats, 2.5)),
        "ci_hi": float(np.percentile(stats, 97.5)),
        "p_gt0": float((1 + np.count_nonzero(stats <= 0.0)) / (stats.size + 1)),
        "n_blocks": nb,
        "B": int(stats.size),
        "block_size_min": int(min(len(block) for block in blocks)),
        "block_size_max": int(max(len(block) for block in blocks)),
    }


def bh_fdr(pvals) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted p-values (q-values)."""
    p = np.asarray(pvals, np.float64)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out
