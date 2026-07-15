"""Lightweight loader for the canonical h5's 1D label/index columns.

Loads only the small 1D arrays (y, cell, chrom, pos, split, valid) — a few MB each — not
the multi-GB X_fine/X_coarse tensors. Used for M0 construction and metric evaluation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.canonical.splits import CANONICAL_H5


def load_columns(h5_path: str | Path = CANONICAL_H5) -> dict:
    import h5py

    with h5py.File(str(h5_path), "r") as f:
        cols = {
            "y": f["y"][:].astype(np.float64),
            "cell": f["cell_line_id"][:].astype(np.int64),
            "chrom": f["chrom_id"][:].astype(np.int64),
            "pos": f["sample_pos"][:].astype(np.int64),
            "split": f["split_id"][:].astype(np.int64),
            "valid": f["valid_mask"][:].astype(bool),
        }
    n = cols["y"].shape[0]
    assert all(v.shape[0] == n for v in cols.values()), "column length mismatch"
    return cols
