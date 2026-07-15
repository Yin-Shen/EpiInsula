"""Canonical, single-source-of-truth definitions for the cross-cell insulation-score
(IS) deviation benchmark.

This package LOCKS the definitions used everywhere downstream and DEPRECATES all prior
deviation/M0/metric implementations (mapping_transfer.transfer_metrics Def B,
mapping_transfer.deviation_eval Def A, scripts/statistics/*). Import from here ONLY.

Locked definitions
-------------------
* M0(locus) = mean over SOURCE cells of raw true IS.
    - train/val role: leave-one-out within the source cells.
    - test role:      full source mean (target cell excluded by construction);
                      a test locus is included iff present in ALL source cells.
* All models predict raw IS (no target transform).
* deviation = pearson(pred - M0, y - M0), per cell, NaN-guarded.
* m0_pearson = pearson(M0, y)  (the inflation quantity).
* Splits (frozen): val = chr8; test = chr11, chr16, chr22; train = the rest.
* LOCO: source = the other 3 cells; target held out; target labels never enter
  train / val / early-stop / model-selection. seeds = 42, 43, 44.
* Stats: block-bootstrap 95% CI (B=2000, contiguous >=50-bin blocks, never spanning a
  chromosome) + AR(1) n_eff + Fisher CI + BH-FDR across the method x cell grid.
* "Broadly beats M0" = raw deviation >= 0.10 with BH-FDR < 0.05 and block-bootstrap
  CI lower >= 0.05 on all four cells. Partial correlation and affine-M0 floors are
  diagnostics only.
"""
from __future__ import annotations

from src.canonical.splits import (
    CELLS,
    SEEDS,
    TEST_CHROMS,
    VAL_CHROMS,
    CANONICAL_H5,
    chrom_split,
    load_maps,
    source_cells,
)
from src.canonical.metrics import (
    HEADLINE_METRIC,
    FDR_ALPHA,
    CLEAR_MARGIN_POINT,
    CLEAR_MARGIN_CI_LOWER,
    pearson,
    spearman,
    deviation_pearson,
    deviation_floor,
    deviation_gain,
    partial_deviation,
    m0_pearson,
    core_metrics,
    passes_broad_m0_beat,
)
from src.canonical.consensus import (
    locus_key,
    build_consensus,
    m0_full,
    m0_loo,
    target_test_arrays,
)
from src.canonical.stats import (
    ar1_neff,
    ar1_neff_by_chrom,
    fisher_ci,
    build_blocks,
    block_bootstrap_stat,
    bh_fdr,
)
from src.canonical.normalization import INPUT_CLIP, TARGET_TRANSFORM, describe

__all__ = [
    "CELLS", "SEEDS", "TEST_CHROMS", "VAL_CHROMS", "CANONICAL_H5",
    "chrom_split", "load_maps", "source_cells",
    "HEADLINE_METRIC", "FDR_ALPHA", "CLEAR_MARGIN_POINT", "CLEAR_MARGIN_CI_LOWER",
    "pearson", "spearman", "deviation_pearson", "deviation_floor", "deviation_gain",
    "partial_deviation", "m0_pearson", "core_metrics",
    "passes_broad_m0_beat",
    "locus_key", "build_consensus", "m0_full", "m0_loo", "target_test_arrays",
    "ar1_neff", "ar1_neff_by_chrom", "fisher_ci", "build_blocks",
    "block_bootstrap_stat", "bh_fdr",
    "INPUT_CLIP", "TARGET_TRANSFORM", "describe",
]
