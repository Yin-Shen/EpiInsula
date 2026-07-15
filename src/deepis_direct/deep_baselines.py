"""Classic deep-learning baselines for the EpiInsula architecture ablation.

Four additional backbones that share the DilatedISRegressor interface EXACTLY
(``forward: (batch, n_tracks, length) -> (batch,)`` scalar IS regression, plus
``count_parameters()``) and the same stem -> backbone -> [center || mean] pool
-> MLP head skeleton, so only ``--backbone`` selects which one is trained by
scripts/deepis_direct/train_backbone.py -- identical data pipeline, loss,
optimizer, early-stopping, and chr10/16/20 split.

These are deliberately "familiar" sequence models, complementary to the
Transformer / hybrid / SSM arms in backbones.py:

Variant E: LSTMBaseline
  -- conv stem (6 tracks -> width) then a bidirectional LSTM over the length
     axis; the LSTM output is [center-position || mean-over-length] pooled and
     fed to the same MLP head. Recurrent long-range mixer (no attention, no
     dilation).

Variant F: GRUBaseline
  -- identical to LSTMBaseline but with a bidirectional GRU (fewer gate
     parameters per hidden unit, so a wider hidden state for a comparable
     count).

Variant G: TCNBaseline
  -- a temporal convolutional network (Bai, Kolter & Koltun 2018): stacked
     residual blocks of *weight-normalized*, *causal* (left-padded then
     chomped) dilated 1D convolutions. Distinct from the reference dilated CNN
     in spirit: weight-norm instead of BatchNorm, causal instead of symmetric
     padding, two convs per residual block, and a kernel/dilation schedule
     (kernel 5, dilations 1,2,4,8,16) chosen so the causal receptive field
     still spans the window. Kept near the reference 583,681-param budget.

Variant H: MLPBaseline
  -- a genuine "floor" deep model with no sequence-structure inductive bias:
     the window is adaptive-average-pooled along length to a fixed number of
     bins, flattened to a fixed-length vector, and passed through a plain MLP.
     Any performance here is what a permutation-agnostic (up to the coarse
     pooling grid) dense network can extract.

All four expose a frozen dataclass config, ``forward`` with the shared
interface, and ``count_parameters()``. The module-level ``PARAM_COUNTS`` dict
reports the ACTUAL parameter count of each model at its default config
(computed by instantiation at import time, not hand-copied), and
``DEEP_BASELINES`` maps the backbone name to ``(class, config_class)`` for
registration into backbones.BACKBONES.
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
# Variant E: bidirectional LSTM backbone
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LSTMConfig:
    n_tracks: int = 6
    stem_width: int = 64        # conv-stem channels feeding the recurrence
    hidden: int = 200           # per-direction LSTM hidden size (tuned to ~583k params)
    n_layers: int = 1
    stem_kernel: int = 7
    dropout: float = 0.3
    head_hidden: int = 192

    def __post_init__(self) -> None:
        if self.n_tracks <= 0 or self.stem_width <= 0 or self.hidden <= 0:
            raise ValueError("n_tracks, stem_width, hidden must be positive")
        if self.stem_kernel % 2 == 0:
            raise ValueError("stem_kernel must be odd so padding keeps the length")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class LSTMBaseline(nn.Module):
    """Conv stem -> bidirectional LSTM over length -> [center || mean] head."""

    def __init__(self, config: LSTMConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or LSTMConfig()
        self.stem = nn.Sequential(
            nn.Conv1d(c.n_tracks, c.stem_width, kernel_size=c.stem_kernel,
                      padding=c.stem_kernel // 2),
            nn.BatchNorm1d(c.stem_width),
            nn.GELU(),
        )
        self.rnn = nn.LSTM(
            input_size=c.stem_width, hidden_size=c.hidden, num_layers=c.n_layers,
            batch_first=True, bidirectional=True,
            dropout=c.dropout if c.n_layers > 1 else 0.0,
        )
        self.head = _make_head(2 * c.hidden, c.head_hidden, c.dropout)

    def forward(self, coarse: Tensor) -> Tensor:
        if coarse.dim() != 3:
            raise ValueError(f"expected (batch, tracks, length), got {tuple(coarse.shape)}")
        if coarse.shape[1] != self.config.n_tracks:
            raise ValueError(f"expected {self.config.n_tracks} tracks, got {coarse.shape[1]}")
        h = self.stem(coarse)              # (B, stem_width, L)
        h = h.transpose(1, 2)              # (B, L, stem_width)
        h, _ = self.rnn(h)                 # (B, L, 2*hidden)
        L = h.shape[1]
        center = h[:, L // 2, :]
        context = h.mean(dim=1)
        feature = torch.cat([center, context], dim=1)
        return self.head(feature).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# Variant F: bidirectional GRU backbone
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class GRUConfig:
    n_tracks: int = 6
    stem_width: int = 64
    hidden: int = 229           # per-direction GRU hidden size (tuned to ~583k params)
    n_layers: int = 1
    stem_kernel: int = 7
    dropout: float = 0.3
    head_hidden: int = 192

    def __post_init__(self) -> None:
        if self.n_tracks <= 0 or self.stem_width <= 0 or self.hidden <= 0:
            raise ValueError("n_tracks, stem_width, hidden must be positive")
        if self.stem_kernel % 2 == 0:
            raise ValueError("stem_kernel must be odd so padding keeps the length")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class GRUBaseline(nn.Module):
    """Conv stem -> bidirectional GRU over length -> [center || mean] head."""

    def __init__(self, config: GRUConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or GRUConfig()
        self.stem = nn.Sequential(
            nn.Conv1d(c.n_tracks, c.stem_width, kernel_size=c.stem_kernel,
                      padding=c.stem_kernel // 2),
            nn.BatchNorm1d(c.stem_width),
            nn.GELU(),
        )
        self.rnn = nn.GRU(
            input_size=c.stem_width, hidden_size=c.hidden, num_layers=c.n_layers,
            batch_first=True, bidirectional=True,
            dropout=c.dropout if c.n_layers > 1 else 0.0,
        )
        self.head = _make_head(2 * c.hidden, c.head_hidden, c.dropout)

    def forward(self, coarse: Tensor) -> Tensor:
        if coarse.dim() != 3:
            raise ValueError(f"expected (batch, tracks, length), got {tuple(coarse.shape)}")
        if coarse.shape[1] != self.config.n_tracks:
            raise ValueError(f"expected {self.config.n_tracks} tracks, got {coarse.shape[1]}")
        h = self.stem(coarse)
        h = h.transpose(1, 2)
        h, _ = self.rnn(h)
        L = h.shape[1]
        center = h[:, L // 2, :]
        context = h.mean(dim=1)
        feature = torch.cat([center, context], dim=1)
        return self.head(feature).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# Variant F2: plain (vanilla Elman) RNN backbone
# Simplest recurrent baseline: an ungated tanh RNN in place of the gated
# GRU/LSTM cell, same conv stem / head / capacity (~583k params). Shows how an
# ungated recurrence copes with the +/-700 kb (1400-step) sequence.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RNNConfig:
    n_tracks: int = 6
    stem_width: int = 64
    hidden: int = 359           # per-direction vanilla-RNN hidden size (~584k params)
    n_layers: int = 1
    stem_kernel: int = 7
    dropout: float = 0.3
    head_hidden: int = 192

    def __post_init__(self) -> None:
        if self.n_tracks <= 0 or self.stem_width <= 0 or self.hidden <= 0:
            raise ValueError("n_tracks, stem_width, hidden must be positive")
        if self.stem_kernel % 2 == 0:
            raise ValueError("stem_kernel must be odd so padding keeps the length")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class RNNBaseline(nn.Module):
    """Conv stem -> bidirectional vanilla (Elman, tanh) RNN -> [center || mean] head."""

    def __init__(self, config: RNNConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or RNNConfig()
        self.stem = nn.Sequential(
            nn.Conv1d(c.n_tracks, c.stem_width, kernel_size=c.stem_kernel,
                      padding=c.stem_kernel // 2),
            nn.BatchNorm1d(c.stem_width),
            nn.GELU(),
        )
        self.rnn = nn.RNN(
            input_size=c.stem_width, hidden_size=c.hidden, num_layers=c.n_layers,
            nonlinearity="tanh", batch_first=True, bidirectional=True,
            dropout=c.dropout if c.n_layers > 1 else 0.0,
        )
        self.head = _make_head(2 * c.hidden, c.head_hidden, c.dropout)

    def forward(self, coarse: Tensor) -> Tensor:
        if coarse.dim() != 3:
            raise ValueError(f"expected (batch, tracks, length), got {tuple(coarse.shape)}")
        if coarse.shape[1] != self.config.n_tracks:
            raise ValueError(f"expected {self.config.n_tracks} tracks, got {coarse.shape[1]}")
        h = self.stem(coarse)
        h = h.transpose(1, 2)
        h, _ = self.rnn(h)
        L = h.shape[1]
        center = h[:, L // 2, :]
        context = h.mean(dim=1)
        feature = torch.cat([center, context], dim=1)
        return self.head(feature).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# Variant G: Temporal Convolutional Network (weight-norm, causal, dilated)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TCNConfig:
    n_tracks: int = 6
    width: int = 104            # channels per TCN block (tuned to ~583k params)
    kernel: int = 5
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16)
    dropout: float = 0.3
    head_hidden: int = 192

    def __post_init__(self) -> None:
        if self.n_tracks <= 0 or self.width <= 0:
            raise ValueError("n_tracks and width must be positive")
        if self.kernel <= 0:
            raise ValueError("kernel must be positive")
        if not self.dilations:
            raise ValueError("dilations must contain at least one entry")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class _Chomp1d(nn.Module):
    """Remove the trailing ``chomp`` timesteps so a left-padded conv is causal."""

    def __init__(self, chomp: int) -> None:
        super().__init__()
        self.chomp = chomp

    def forward(self, x: Tensor) -> Tensor:
        return x[:, :, : -self.chomp] if self.chomp > 0 else x


class _TemporalBlock(nn.Module):
    """Bai et al. 2018 TCN residual block: two weight-normalized causal dilated
    convs (each followed by GELU + dropout) with a residual connection.
    """

    def __init__(self, width: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = (kernel - 1) * dilation
        self.conv1 = _weight_norm(
            nn.Conv1d(width, width, kernel, padding=pad, dilation=dilation)
        )
        self.chomp1 = _Chomp1d(pad)
        self.conv2 = _weight_norm(
            nn.Conv1d(width, width, kernel, padding=pad, dilation=dilation)
        )
        self.chomp2 = _Chomp1d(pad)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = self.drop(F.gelu(self.chomp1(self.conv1(x))))
        h = self.drop(F.gelu(self.chomp2(self.conv2(h))))
        return x + h


class TCNBaseline(nn.Module):
    """Weight-normalized causal-dilated temporal conv net, same stem/head
    skeleton as the reference CNN but a distinct convolutional scheme.
    """

    def __init__(self, config: TCNConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or TCNConfig()
        # stem also weight-normalized to keep the block-type consistent
        self.stem = nn.Sequential(
            _weight_norm(nn.Conv1d(c.n_tracks, c.width, kernel_size=c.kernel,
                                   padding=c.kernel // 2)),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            _TemporalBlock(c.width, c.kernel, d, c.dropout) for d in c.dilations
        )
        self.head = _make_head(c.width, c.head_hidden, c.dropout)

    def forward(self, coarse: Tensor) -> Tensor:
        if coarse.dim() != 3:
            raise ValueError(f"expected (batch, tracks, length), got {tuple(coarse.shape)}")
        if coarse.shape[1] != self.config.n_tracks:
            raise ValueError(f"expected {self.config.n_tracks} tracks, got {coarse.shape[1]}")
        h = self.stem(coarse)
        for blk in self.blocks:
            h = blk(h)
        center = h[:, :, h.shape[-1] // 2]
        context = h.mean(dim=-1)
        feature = torch.cat([center, context], dim=1)
        return self.head(feature).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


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
    "lstm": (LSTMBaseline, LSTMConfig),
    "gru": (GRUBaseline, GRUConfig),
    "rnn": (RNNBaseline, RNNConfig),
    "tcn": (TCNBaseline, TCNConfig),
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
