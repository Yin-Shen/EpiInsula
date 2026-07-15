"""EpiInsula: a clean, from-scratch direct epigenome -> insulation-score regressor.

This package is intentionally isolated from every prior DeepIS branch
(mapping_transfer / coi / der / transfer_v2 / mechanistic_insulation). It
deliberately contains NONE of:
  - cross-cell consensus M0,
  - residual / deviation reparameterization,
  - leave-one-cell-out as the headline task,
  - differentiable loop-extrusion mechanistic bottleneck.

The task is the simplest honest one: given the six cell-type-specific 1D
epigenomic tracks (ATAC, CTCF, RAD21, H3K4me1, H3K4me3, H3K27ac) in a local
window, directly regress the insulation score (IS) on the 10 kb grid.
"""
from __future__ import annotations

from src.deepis_direct.model import (
    DilatedISRegressor,
    ModelConfig,
)

__all__ = ["DilatedISRegressor", "ModelConfig"]
