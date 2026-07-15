"""Physical-coordinate, gap-aware genomic block resampling utilities.

Blocks never cross chromosomes or missing-coordinate gaps.  Bootstrap draws are
stratified by chromosome and can be reused across cells/conditions to preserve
paired loci and cross-cell dependence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GenomicBlock:
    chrom: int
    start_pos: int
    end_pos: int
    indices: np.ndarray

    @property
    def n_bins(self) -> int:
        return int(len(self.indices))

    @property
    def span_bp(self) -> int:
        return int(self.end_pos - self.start_pos)


def make_gap_aware_blocks(
    chrom: np.ndarray,
    pos: np.ndarray,
    block_bins: int = 50,
    expected_step_bp: int = 10_000,
) -> list[GenomicBlock]:
    """Partition loci into fixed-bin blocks without crossing physical gaps."""
    chrom = np.asarray(chrom)
    pos = np.asarray(pos)
    if chrom.ndim != 1 or pos.ndim != 1 or len(chrom) != len(pos):
        raise ValueError("chrom and pos must be same-length one-dimensional arrays")
    if block_bins <= 0 or expected_step_bp <= 0:
        raise ValueError("block_bins and expected_step_bp must be positive")
    if len(chrom) == 0:
        raise ValueError("cannot make genomic blocks from no loci")
    keys = np.rec.fromarrays([chrom.astype(np.int64), pos.astype(np.int64)])
    if len(np.unique(keys)) != len(keys):
        raise ValueError("duplicate (chrom, pos) loci are not allowed")

    blocks: list[GenomicBlock] = []
    for chromosome in sorted(int(value) for value in np.unique(chrom)):
        original = np.flatnonzero(chrom == chromosome)
        order = original[np.argsort(pos[original], kind="stable")]
        chromosome_pos = pos[order].astype(np.int64)
        cut_points = np.flatnonzero(np.diff(chromosome_pos) != expected_step_bp) + 1
        for run in np.split(order, cut_points):
            for start in range(0, len(run), block_bins):
                indices = np.asarray(run[start : start + block_bins], dtype=np.int64)
                if len(indices) == 0:
                    continue
                blocks.append(
                    GenomicBlock(
                        chrom=chromosome,
                        start_pos=int(pos[indices[0]]),
                        end_pos=int(pos[indices[-1]]),
                        indices=indices,
                    )
                )
    return blocks


def chromosome_stratified_draws(
    blocks: list[GenomicBlock],
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Sample each chromosome's observed number of blocks with replacement."""
    if not blocks or n_boot <= 0:
        raise ValueError("blocks must be nonempty and n_boot positive")
    by_chrom: dict[int, list[int]] = {}
    for index, block in enumerate(blocks):
        by_chrom.setdefault(block.chrom, []).append(index)
    rng = np.random.default_rng(seed)
    pieces = []
    for chrom in sorted(by_chrom):
        choices = np.asarray(by_chrom[chrom], dtype=np.int64)
        pieces.append(rng.choice(choices, size=(n_boot, len(choices)), replace=True))
    return np.concatenate(pieces, axis=1)


def block_sufficient_statistics(
    x: np.ndarray,
    y: np.ndarray,
    blocks: list[GenomicBlock],
) -> np.ndarray:
    """Return [n,sumx,sumy,sumxx,sumyy,sumxy] for every block."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("x and y must be same-length one-dimensional arrays")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must be finite")
    output = np.empty((len(blocks), 6), dtype=np.float64)
    for block_i, block in enumerate(blocks):
        xb = x[block.indices]
        yb = y[block.indices]
        output[block_i] = (
            len(xb),
            xb.sum(),
            yb.sum(),
            np.dot(xb, xb),
            np.dot(yb, yb),
            np.dot(xb, yb),
        )
    return output


def pearson_from_sufficient_statistics(stats: np.ndarray) -> np.ndarray:
    """Compute Pearson for one or many summed sufficient-statistic rows."""
    stats = np.asarray(stats, dtype=np.float64)
    if stats.shape[-1] != 6:
        raise ValueError("last stats dimension must have length six")
    n, sx, sy, sxx, syy, sxy = np.moveaxis(stats, -1, 0)
    covariance = sxy - sx * sy / n
    variance_x = sxx - sx * sx / n
    variance_y = syy - sy * sy / n
    denominator = np.sqrt(np.maximum(variance_x, 0) * np.maximum(variance_y, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return covariance / denominator


def bootstrap_pearson(
    x: np.ndarray,
    y: np.ndarray,
    blocks: list[GenomicBlock],
    draws: np.ndarray,
) -> np.ndarray:
    """Compute Pearson for each shared block draw without materializing loci."""
    stats = block_sufficient_statistics(x, y, blocks)
    return pearson_from_sufficient_statistics(stats[draws].sum(axis=1))


def block_diagnostics(blocks: list[GenomicBlock]) -> dict:
    sizes = np.asarray([block.n_bins for block in blocks], dtype=np.int64)
    spans = np.asarray([block.span_bp for block in blocks], dtype=np.int64)
    by_chrom: dict[str, int] = {}
    for block in blocks:
        key = str(block.chrom)
        by_chrom[key] = by_chrom.get(key, 0) + 1
    return {
        "n_blocks": int(len(blocks)),
        "blocks_by_chrom": by_chrom,
        "bin_count_min": int(sizes.min()),
        "bin_count_median": float(np.median(sizes)),
        "bin_count_max": int(sizes.max()),
        "span_bp_min": int(spans.min()),
        "span_bp_median": float(np.median(spans)),
        "span_bp_max": int(spans.max()),
    }

