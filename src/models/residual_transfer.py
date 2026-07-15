"""M0 + delta residual transfer model for leakage-free LOCO zero-shot prediction.

Design: reuse the proven Phase1FiLMBaseline encoder (positional encoding + full coarse
cross-attention + center-token pooling) as a fixed-vocabulary backbone with use_cell_film
DISABLED (so no per-cell embedding can leak target identity). The backbone consumes the
concatenated input [raw target X (11ch) | delta_X over epigenetic channels (6ch)] = 17ch,
pools it to a feature vector, which is concatenated with an embedding of the M0 baseline
features (M0_y consensus, donor disagreement) and decoded into the residual delta_y_hat.

Final prediction is reconstructed downstream as y_hat = M0_y + delta_y_hat.

This file ADDS a model; it does not modify Phase1FiLMBaseline.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.baseline import Phase1FiLMBaseline

DEFAULT_BACKBONE = dict(
    hidden=384,
    dropout=0.15,
    n_heads=6,
    n_layers=4,
    per_signal_channels=44,
    use_positional_encoding=True,
    coarse_attention_mode="full",
    include_center_token=True,
    max_position_tokens=512,
)


class ResidualTransferModel(nn.Module):
    def __init__(
        self,
        n_model_channels: int = 17,
        m0_feature_dim: int = 2,
        backbone_kwargs: dict | None = None,
    ) -> None:
        super().__init__()
        kw = dict(DEFAULT_BACKBONE)
        if backbone_kwargs:
            kw.update(backbone_kwargs)
        hidden = int(kw["hidden"])
        dropout = float(kw["dropout"])
        self.hidden = hidden
        self.dropout = dropout
        self.m0_embed_dim = hidden // 2
        self.backbone = Phase1FiLMBaseline(
            n_cell_lines=1,
            n_signals=n_model_channels,
            use_cell_film=False,  # critical: no per-cell identity leakage
            **kw,
        )
        self.pooled_dim = int(self.backbone.pooled_feature_dim)
        self.m0_proj = nn.Sequential(
            nn.Linear(m0_feature_dim, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, hidden // 2),
        )
        self.delta_head = nn.Sequential(
            nn.Linear(self.pooled_dim + hidden // 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 4),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden // 4, 1),
        )
        self.context_feat_dim = self.pooled_dim + self.m0_embed_dim
        self.register_buffer("_dummy_cell", torch.zeros(1, dtype=torch.long), persistent=False)

    def context_features(self, fine: torch.Tensor, coarse: torch.Tensor, m0_feats: torch.Tensor) -> torch.Tensor:
        """Pooled backbone features concatenated with the M0 embedding (the 'context' vector)."""
        pooled = self.encode(fine, coarse)
        m0e = self.m0_proj(m0_feats)
        return torch.cat([pooled, m0e], dim=-1)

    def encode(self, fine: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        cell = self._dummy_cell.expand(fine.shape[0])
        return self.backbone.pooled_features(fine, coarse, cell)

    def forward(
        self,
        fine: torch.Tensor,
        coarse: torch.Tensor,
        m0_feats: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor:
        feat = self.context_features(fine, coarse, m0_feats)
        delta_hat = self.delta_head(feat).squeeze(-1)
        if return_features:
            return delta_hat, feat
        return delta_hat

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
