"""EpiInsula: direct regression of the Hi-C insulation score from epigenomic tracks.

Given the six cell-type-specific 1-D epigenomic tracks (ATAC, CTCF, RAD21,
H3K4me1, H3K4me3, H3K27ac) in a local window, the model directly regresses the
insulation score (IS) on the 10 kb grid, one model per cell type.
"""
from __future__ import annotations

from src.deepis_direct.model import (
    DilatedISRegressor,
    ModelConfig,
)

__all__ = ["DilatedISRegressor", "ModelConfig"]
