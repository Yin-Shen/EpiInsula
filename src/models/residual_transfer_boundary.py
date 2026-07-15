"""Residual transfer model with an explicit mechanism (boundary) branch + gating.

Extends ResidualTransferModel with a boundary-feature pathway. A per-locus gate decides
how much to trust the mechanism head (CTCF/cohesin/accessibility boundary summaries) vs the
general context encoder. Three ablation modes are supported so the contribution of the
branch and of the gate can be measured independently:

  no_boundary_branch          : delta = head_context(h)                  (== base model)
  boundary_branch_without_gate: delta = head_boundary([h, b])            (always mechanism)
  boundary_branch_with_gate   : delta = g*head_boundary([h,b]) + (1-g)*head_context(h)

where h is the context vector (pooled backbone + M0 embedding) and b is the boundary MLP
embedding. This file ADDS a model; it does not modify Phase1FiLMBaseline or ResidualTransferModel.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.features.boundary_features import (
    N_BOUNDARY_FEATURES,
    BoundaryChannelIndex,
    compute_boundary_features,
)
from src.models.residual_transfer import ResidualTransferModel

BOUNDARY_MODES = ("no_boundary_branch", "boundary_branch_without_gate", "boundary_branch_with_gate")


class ResidualTransferBoundaryModel(ResidualTransferModel):
    def __init__(
        self,
        n_model_channels: int = 17,
        m0_feature_dim: int = 2,
        backbone_kwargs: dict | None = None,
        boundary_mode: str = "boundary_branch_with_gate",
        boundary_hidden: int = 128,
        channel_index: BoundaryChannelIndex | None = None,
    ) -> None:
        super().__init__(n_model_channels=n_model_channels, m0_feature_dim=m0_feature_dim,
                         backbone_kwargs=backbone_kwargs)
        if boundary_mode not in BOUNDARY_MODES:
            raise ValueError(f"unknown boundary_mode {boundary_mode!r}; allowed {BOUNDARY_MODES}")
        self.boundary_mode = boundary_mode
        self.channel_index = channel_index or BoundaryChannelIndex()
        h_dim = self.context_feat_dim
        self.boundary_mlp = nn.Sequential(
            nn.Linear(N_BOUNDARY_FEATURES, boundary_hidden),
            nn.LayerNorm(boundary_hidden),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(boundary_hidden, boundary_hidden),
            nn.GELU(),
        )
        self.head_boundary = nn.Sequential(
            nn.Linear(h_dim + boundary_hidden, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden, self.hidden // 4),
            nn.GELU(),
            nn.Linear(self.hidden // 4, 1),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(h_dim + boundary_hidden, self.hidden // 4),
            nn.GELU(),
            nn.Linear(self.hidden // 4, 1),
        )

    def forward(
        self,
        fine: torch.Tensor,
        coarse: torch.Tensor,
        m0_feats: torch.Tensor,
        return_features: bool = False,
        return_gate: bool = False,
    ) -> torch.Tensor:
        h = self.context_features(fine, coarse, m0_feats)
        if self.boundary_mode == "no_boundary_branch":
            delta_hat = self.delta_head(h).squeeze(-1)
            gate = torch.zeros(h.shape[0], device=h.device, dtype=h.dtype)
        else:
            b = self.boundary_mlp(compute_boundary_features(fine, self.channel_index))
            hb = torch.cat([h, b], dim=-1)
            boundary_out = self.head_boundary(hb).squeeze(-1)
            if self.boundary_mode == "boundary_branch_without_gate":
                delta_hat = boundary_out
                gate = torch.ones(h.shape[0], device=h.device, dtype=h.dtype)
            else:
                gate = torch.sigmoid(self.gate_mlp(hb)).squeeze(-1)
                context_out = self.delta_head(h).squeeze(-1)
                delta_hat = gate * boundary_out + (1.0 - gate) * context_out
        outs = (delta_hat,)
        if return_features:
            outs = outs + (h,)
        if return_gate:
            outs = outs + (gate,)
        return outs[0] if len(outs) == 1 else outs
