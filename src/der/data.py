"""DER data: wrap the leakage-proven residual LOCO datasets and append the 2 CTCF
motif-orientation channels (looked up by (chrom, sample_pos) from the motif companion).

Result: fine_in [19,100], coarse_in [19,500] = [raw11 | delta_epi6 | CTCF_FWD,CTCF_REV].
residual_data.py is NOT modified; the canonical M0/leakage contract is unchanged.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from mapping_transfer.residual_data import (
    build_loco_data,
    build_target_residual,
    ResidualLOCODataset,
)
from src.canonical.consensus import locus_key

MOTIF_COMPANION = Path("/home/coder/DeepIS_v8/data/processed/motif_companion_ctcf.h5")


class MotifCompanion:
    def __init__(self, path: str | Path = MOTIF_COMPANION):
        with h5py.File(str(path), "r") as f:
            self.key = f["key"][:].astype(np.int64)
            self.fine = f["fine_motif"][:].astype(np.float32)    # [U,2,100]
            self.coarse = f["coarse_motif"][:].astype(np.float32)  # [U,2,500]

    def lookup(self, chrom: np.ndarray, pos: np.ndarray):
        k = locus_key(chrom, pos)
        j = np.searchsorted(self.key, k)
        jc = np.clip(j, 0, self.key.size - 1)
        found = self.key[jc] == k
        if not found.all():
            raise KeyError(f"{int((~found).sum())} loci absent from motif companion "
                           f"(rebuild build_motif_companion.py against the same h5)")
        return self.fine[jc], self.coarse[jc]


def _append_motif(ds: ResidualLOCODataset, mc: MotifCompanion) -> ResidualLOCODataset:
    mf, mco = mc.lookup(ds.chrom, ds.pos)
    ds.fine_in = np.concatenate([ds.fine_in, mf], axis=1).astype(np.float32)    # 17 -> 19
    ds.coarse_in = np.concatenate([ds.coarse_in, mco], axis=1).astype(np.float32)
    return ds


def build_der_loco(target_key: str, clip: float = 5.0, debug_max_per_chrom: int | None = None,
                   motif_path: str | Path = MOTIF_COMPANION):
    loco = build_loco_data(target_key, clip=clip, debug_max_per_chrom=debug_max_per_chrom)
    mc = MotifCompanion(motif_path)
    for ds in (loco.train, loco.val, loco.test):
        _append_motif(ds, mc)
    return loco


def build_der_target(target_key: str, chrom_role: str, clip: float = 5.0,
                     debug_max_per_chrom: int | None = None,
                     motif_path: str | Path = MOTIF_COMPANION) -> ResidualLOCODataset:
    ds = build_target_residual(target_key, chrom_role, clip=clip,
                               debug_max_per_chrom=debug_max_per_chrom)
    return _append_motif(ds, MotifCompanion(motif_path))
