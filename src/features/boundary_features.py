"""Mechanism-aware boundary features for the cross-cell transfer residual model.

These are interpretable, low-dimensional summaries of the fine-resolution input window
around the locus center (the fine window spans +/-10 kb at 200 bp resolution, so the whole
fine window IS the center +/-10 kb). They encode the loop-extrusion / insulation mechanism
explicitly (CTCF and cohesin RAD21 occupancy, accessibility, their colocalization, and the
target-vs-source-consensus delta of each), so the model can route boundary-like loci through
a mechanism head instead of relying purely on the learned context encoder.

Features are computed as differentiable torch ops on the concatenated model input tensor
[raw target X (11ch) | delta_X over the 6 epigenetic channels (6ch)] (fine resolution).

Channel layout (default), matching mapping_transfer.residual_data:
  raw:   ATAC=0, CTCF=1, RAD21=5
  delta: dATAC=11, dCTCF=12, dRAD21=16
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

# 5 window stats for CTCF + 5 for RAD21 + 4 for ATAC + 1 colocalization  = 15 (raw)
# same 15 on the delta channels                                          = 15 (delta)
N_BOUNDARY_FEATURES = 30


@dataclass(frozen=True)
class BoundaryChannelIndex:
    atac: int = 0
    ctcf: int = 1
    rad21: int = 5
    delta_atac: int = 11
    delta_ctcf: int = 12
    delta_rad21: int = 16


def _window_stats(s: torch.Tensor) -> torch.Tensor:
    """s: (B, L). Returns (B, 5): max, mean, left_mean, right_mean, left_right_diff."""
    L = s.shape[1]
    mid = max(1, L // 2)
    smax = s.amax(dim=1)
    smean = s.mean(dim=1)
    left_mean = s[:, :mid].mean(dim=1)
    right_mean = s[:, mid:].mean(dim=1)
    lr_diff = left_mean - right_mean
    return torch.stack([smax, smean, left_mean, right_mean, lr_diff], dim=1)


def _atac_stats(s: torch.Tensor) -> torch.Tensor:
    """s: (B, L). Returns (B, 4): max, mean, slope, local_sharpness."""
    B, L = s.shape
    smax = s.amax(dim=1)
    smean = s.mean(dim=1)
    t = torch.linspace(-1.0, 1.0, steps=L, device=s.device, dtype=s.dtype)
    t = t - t.mean()
    denom = (t * t).sum().clamp_min(1e-8)
    slope = ((s - smean.unsqueeze(1)) * t.unsqueeze(0)).sum(dim=1) / denom
    fifth = max(1, L // 5)
    center = s[:, 2 * L // 5: 3 * L // 5 + 1].mean(dim=1)
    flanks = 0.5 * (s[:, :fifth].mean(dim=1) + s[:, -fifth:].mean(dim=1))
    local_sharpness = center - flanks
    return torch.stack([smax, smean, slope, local_sharpness], dim=1)


def _feature_block(fine: torch.Tensor, atac_i: int, ctcf_i: int, rad21_i: int) -> torch.Tensor:
    ctcf = _window_stats(fine[:, ctcf_i, :])      # (B,5)
    rad21 = _window_stats(fine[:, rad21_i, :])    # (B,5)
    atac = _atac_stats(fine[:, atac_i, :])        # (B,4)
    coloc = (fine[:, ctcf_i, :] * fine[:, rad21_i, :]).mean(dim=1, keepdim=True)  # (B,1)
    return torch.cat([ctcf, rad21, atac, coloc], dim=1)  # (B,15)


def compute_boundary_features(fine: torch.Tensor, idx: BoundaryChannelIndex | None = None) -> torch.Tensor:
    """fine: (B, C, L) concatenated [raw | delta]. Returns (B, N_BOUNDARY_FEATURES)."""
    idx = idx or BoundaryChannelIndex()
    raw = _feature_block(fine, idx.atac, idx.ctcf, idx.rad21)             # (B,15)
    delta = _feature_block(fine, idx.delta_atac, idx.delta_ctcf, idx.delta_rad21)  # (B,15)
    return torch.cat([raw, delta], dim=1)  # (B,30)
