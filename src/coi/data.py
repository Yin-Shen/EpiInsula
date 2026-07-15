"""COI data: thin reuse of the leakage-proven 17-ch residual LOCO datasets.

COI drops CTCF motif orientation entirely (proven inert in R5/R6), so it needs only the
canonical residual LOCO data (raw11 | delta_epi6). No motif companion. The leakage
contract is exactly that of mapping_transfer.residual_data (target IS label never enters
M0 / train / val / early-stop / selection).
"""
from __future__ import annotations

from mapping_transfer.residual_data import (  # re-export
    build_loco_data,
    build_target_residual,
)

# channel indices in the 17-ch residual model input [raw(11) | delta_epi(6)]
ATAC_IDX, RAD21_IDX = 0, 5
DATAC_IDX, DRAD21_IDX = 11, 16

__all__ = ["build_loco_data", "build_target_residual",
           "ATAC_IDX", "RAD21_IDX", "DATAC_IDX", "DRAD21_IDX"]
