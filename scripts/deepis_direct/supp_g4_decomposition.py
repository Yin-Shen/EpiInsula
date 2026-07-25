#!/usr/bin/env python3
"""Per-cell consensus-relative decomposition summary for Supplementary Figure S1.

Input
  results/deepis_direct/clean_outer_cv/clean_oof_seedwise.csv
    Written by scripts/deepis_direct/analyze_clean_outer_oof.py. The rows with
    analysis == "deviation" hold, for every outer fold x cell x seed, the three
    consensus-referenced estimators computed on the standardized out-of-fold
    predictions of that run:
      incremental_r2_vs_consensus            1 - SSE(model) / SSE(consensus)
      partial_pearson_controlling_consensus  partial Pearson r(pred, truth | consensus)
      dev_pearson                            Pearson r(pred - consensus, truth - consensus)
    The consensus of a cell is the mean measured insulation of the other three
    cells at the same locus.

Aggregation
  The manuscript reports single-model (seedwise) performance, so each outer fold
  contributes the mean of its three seeds, and the five outer folds are then the
  units of the per-cell summary. The point estimate is the mean of the five fold
  values; the interval is a Student-t 95% interval across those five fold blocks,
  mean +/- t * sd / sqrt(5) with 4 degrees of freedom. Folds are the resampling
  unit because outer folds hold out disjoint chromosome sets, whereas loci inside
  a fold are spatially autocorrelated.

Output
  results/deepis_direct/supplement/g4_decomposition.csv
    One row per cell, values rounded to four decimals:
      cell, inc_r2, inc_lo, inc_hi, partial_r, partial_lo, partial_hi,
      dev_pearson, dev_lo, dev_hi
    Read by scripts/deepis_direct/figures_v3_R/supp_g4.R, which plots inc_* in
    panel A ("delta R2 vs consensus") and partial_* in panel B
    ("partial r | consensus"). The dev_* columns are carried for reference and
    are not plotted.

Note on the estimand
  These are seedwise, fold-block quantities. The pooled three-seed ensemble
  incremental R2 stored in clean_outer_cv/clean_oof_analysis.json
  (story_kill_rule.point_incremental_r2) is a different estimand and has
  different values; the sign pattern across cells is the same.

Usage
  PYTHONPATH=<repo root> python3 scripts/deepis_direct/supp_g4_decomposition.py
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
SEED_CSV = ROOT / "results/deepis_direct/clean_outer_cv/clean_oof_seedwise.csv"
OUT_CSV = ROOT / "results/deepis_direct/supplement/g4_decomposition.csv"

# Display names in the order used by the figure theme (CELL_LEVELS).
CELLS = [("H1-hESC", "h1hesc"), ("GM12878", "gm12878"), ("IMR-90", "imr90"), ("K562", "k562")]

# Estimator column in the seedwise table -> output column prefix.
ESTIMATORS = [
    ("incremental_r2_vs_consensus", "inc_r2", "inc_lo", "inc_hi"),
    ("partial_pearson_controlling_consensus", "partial_r", "partial_lo", "partial_hi"),
    ("dev_pearson", "dev_pearson", "dev_lo", "dev_hi"),
]

N_FOLDS = 5
# Two-sided 95% Student-t critical value for 4 degrees of freedom, tabulated to
# three decimals (exact value 2.776445). The tabulated value is kept so that the
# figure input is bit-stable; the difference moves a CI bound by at most 1e-4.
T_CRIT_95_DF4 = 2.776
DECIMALS = 4


def fold_block_summary(values: pd.Series, folds: pd.Series) -> tuple[float, float, float]:
    """Mean over outer folds (seeds averaged within fold) and its Student-t 95% interval."""
    fold_means = values.groupby(folds).mean().sort_index().to_numpy(dtype=np.float64)
    if fold_means.size != N_FOLDS:
        raise ValueError(f"expected {N_FOLDS} outer folds, found {fold_means.size}")
    mean = float(fold_means.mean())
    stderr = float(fold_means.std(ddof=1) / np.sqrt(fold_means.size))
    half_width = T_CRIT_95_DF4 * stderr
    return mean, mean - half_width, mean + half_width


def build_rows(table: pd.DataFrame) -> list[dict]:
    rows = []
    for display, cell in CELLS:
        subset = table[table["cell"] == cell]
        if subset.empty:
            raise ValueError(f"no deviation rows for cell {cell} in {SEED_CSV}")
        row = {"cell": display}
        for column, point_name, lo_name, hi_name in ESTIMATORS:
            mean, lo, hi = fold_block_summary(subset[column], subset["fold"])
            row[point_name] = round(mean, DECIMALS)
            row[lo_name] = round(lo, DECIMALS)
            row[hi_name] = round(hi, DECIMALS)
        rows.append(row)
    return rows


def main() -> int:
    table = pd.read_csv(SEED_CSV)
    table = table[table["analysis"] == "deviation"]
    rows = build_rows(table)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"{row['cell']:<8} inc_r2 {row['inc_r2']:+.4f} [{row['inc_lo']:+.4f}, {row['inc_hi']:+.4f}]"
            f"  partial_r {row['partial_r']:.4f} [{row['partial_lo']:.4f}, {row['partial_hi']:.4f}]"
        )
    print(f"wrote {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
