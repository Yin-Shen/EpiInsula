"""Learned baselines evaluated alongside EpiInsula.

Both consume the identical (B, 6, 1400) input and predict the centre-bin
insulation score, so any difference in accuracy reflects the architecture and
not the information available to it.

  MLP        flattened window through fully connected layers, no weight sharing
             along the genome and no locality prior.
  SimpleCNN  a shallow convolutional stack without dilation or residual
             connections, isolating the contribution of those two components.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:  # new API (torch >= 2.1); falls back to the legacy helper if unavailable
    from torch.nn.utils.parametrizations import weight_norm as _weight_norm
except Exception:  # pragma: no cover - environment fallback
    from torch.nn.utils import weight_norm as _weight_norm


# --------------------------------------------------------------------------
# Shared pooled MLP head: [center-position feature || mean-over-length] -> IS.
# Matches DilatedISRegressor.head exactly (Linear -> GELU -> Dropout -> Linear).
# --------------------------------------------------------------------------
def _make_head(feature_width: int, head_hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(2 * feature_width, head_hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(head_hidden, 1),
    )






















# --------------------------------------------------------------------------
# Variant H: pooled MLP floor
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class MLPConfig:
    n_tracks: int = 6
    pool_bins: int = 32         # adaptive-avg-pool the length axis to this many bins
    hidden: int = 494           # MLP hidden width (tuned to ~583k params)
    n_hidden_layers: int = 3
    dropout: float = 0.3

    def __post_init__(self) -> None:
        if self.n_tracks <= 0 or self.pool_bins <= 0 or self.hidden <= 0:
            raise ValueError("n_tracks, pool_bins, hidden must be positive")
        if self.n_hidden_layers <= 0:
            raise ValueError("n_hidden_layers must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class MLPBaseline(nn.Module):
    """Length-pool the window to a fixed vector, then a plain MLP -> IS.

    No sequence-structure inductive bias beyond the fixed coarse pooling grid;
    this is the deliberate deep "floor" for the architecture ablation.
    """

    def __init__(self, config: MLPConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or MLPConfig()
        self.pool = nn.AdaptiveAvgPool1d(c.pool_bins)
        in_dim = c.n_tracks * c.pool_bins
        layers: list[nn.Module] = []
        prev = in_dim
        for _ in range(c.n_hidden_layers):
            layers += [nn.Linear(prev, c.hidden), nn.GELU(), nn.Dropout(c.dropout)]
            prev = c.hidden
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, coarse: Tensor) -> Tensor:
        if coarse.dim() != 3:
            raise ValueError(f"expected (batch, tracks, length), got {tuple(coarse.shape)}")
        if coarse.shape[1] != self.config.n_tracks:
            raise ValueError(f"expected {self.config.n_tracks} tracks, got {coarse.shape[1]}")
        h = self.pool(coarse)               # (B, n_tracks, pool_bins)
        h = h.flatten(1)                    # (B, n_tracks * pool_bins)
        return self.mlp(h).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Variant I: plain (vanilla) CNN baseline -- stacked non-dilated, non-residual
# convolutions. Distinct from the dilated-residual reference (EpiInsula); the
# "simple CNN" architecture baseline. Parameter count is NOT matched (natural
# simple config), per the same-input architecture-comparison design.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SimpleCNNConfig:
    n_tracks: int = 6
    width: int = 96
    kernel: int = 7
    n_layers: int = 4           # plain stacked convs (no dilation, no residual)
    dropout: float = 0.3
    head_hidden: int = 192

    def __post_init__(self) -> None:
        if self.n_tracks <= 0 or self.width <= 0:
            raise ValueError("n_tracks and width must be positive")
        if self.kernel % 2 == 0:
            raise ValueError("kernel must be odd so padding keeps the length")
        if self.n_layers <= 0:
            raise ValueError("n_layers must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class SimpleCNNBaseline(nn.Module):
    """Plain stacked 1D convolutions (no dilation, no residual) -> [center || mean]
    head. Vanilla-CNN architecture baseline, contrasting the dilated-residual
    reference to isolate the contribution of the multi-scale dilated design.
    """

    def __init__(self, config: SimpleCNNConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or SimpleCNNConfig()
        layers: list[nn.Module] = [
            nn.Conv1d(c.n_tracks, c.width, c.kernel, padding=c.kernel // 2),
            nn.BatchNorm1d(c.width), nn.GELU(),
        ]
        for _ in range(c.n_layers - 1):
            layers += [
                nn.Conv1d(c.width, c.width, c.kernel, padding=c.kernel // 2),
                nn.BatchNorm1d(c.width), nn.GELU(), nn.Dropout(c.dropout),
            ]
        self.conv = nn.Sequential(*layers)
        self.head = _make_head(c.width, c.head_hidden, c.dropout)

    def forward(self, coarse: Tensor) -> Tensor:
        if coarse.dim() != 3:
            raise ValueError(f"expected (batch, tracks, length), got {tuple(coarse.shape)}")
        if coarse.shape[1] != self.config.n_tracks:
            raise ValueError(f"expected {self.config.n_tracks} tracks, got {coarse.shape[1]}")
        h = self.conv(coarse)
        center = h[:, :, h.shape[-1] // 2]
        context = h.mean(dim=-1)
        feature = torch.cat([center, context], dim=1)
        return self.head(feature).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# Registration table + honestly-computed parameter counts.
# --------------------------------------------------------------------------
DEEP_BASELINES: dict[str, tuple[type[nn.Module], type]] = {
    "mlp": (MLPBaseline, MLPConfig),
    "simplecnn": (SimpleCNNBaseline, SimpleCNNConfig),
}


def _default_param_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for name, (cls, cfg_cls) in DEEP_BASELINES.items():
        counts[name] = cls(cfg_cls()).count_parameters()
    return counts


# ACTUAL parameter count of each baseline at its default config, computed by
# instantiation at import time (not a hand-copied constant).
PARAM_COUNTS: dict[str, int] = _default_param_counts()
