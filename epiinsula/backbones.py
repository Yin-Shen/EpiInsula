"""Registry of implemented same-input comparison models.

Every registered model accepts ``(batch, 6, length)`` epigenomic tensors and
returns one centre-bin insulation-score prediction per sample. The registry
contains two general learned controls (MLP and shallow non-dilated CNN) and one
regression control based on CT-TADB. The reference dilated residual CNN is
instantiated directly by :mod:`epiinsula.model` rather than registered here.
"""
from __future__ import annotations

from epiinsula.deep_baselines import DEEP_BASELINES
from epiinsula.tad_methods import TAD_METHOD_BASELINES


BACKBONES: dict[str, tuple] = {
    **DEEP_BASELINES,
    **TAD_METHOD_BASELINES,
}
