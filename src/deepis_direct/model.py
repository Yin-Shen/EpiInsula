"""Direct epigenome -> insulation-score regression model.

Architecture (clean Basenji/Akita-style 1D dilated residual CNN):

    coarse window (B, n_tracks, L)            # L bins of `coarse_bp` each, e.g. 500 x 1 kb = +/-250 kb
        -> stem conv (channels -> width)
        -> n_blocks dilated residual blocks   # dilations 1,2,4,... cover the whole window
        -> [center-bin feature  ||  global-mean context]
        -> MLP head -> scalar IS at the window center

The model never receives a cell-identity label: cell specificity is carried
only by the six cell-type-specific input tracks (C.Origami paradigm). With only
four cell lines a free cell-ID embedding would degenerate into a lookup table,
so it is deliberately omitted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    """Immutable configuration for :class:`DilatedISRegressor`."""

    n_tracks: int = 6
    width: int = 128            # reference recipe (583,681 params); was 192 -- aligned to the paper
    stem_kernel: int = 7
    block_kernel: int = 3
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    dropout: float = 0.3        # reference recipe; was 0.1 -- aligned to the paper
    head_hidden: int = 192
    residual: bool = True       # False disables the residual add (backbone-ablation OFAT)

    def __post_init__(self) -> None:
        if self.n_tracks <= 0:
            raise ValueError("n_tracks must be positive")
        if self.width <= 0:
            raise ValueError("width must be positive")
        if self.stem_kernel % 2 == 0 or self.block_kernel % 2 == 0:
            raise ValueError("kernels must be odd so padding keeps the length")
        if not self.dilations:
            raise ValueError("dilations must contain at least one entry")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class DilatedResidualBlock(nn.Module):
    """BN -> dilated conv -> GELU -> 1x1 conv -> dropout, with a residual add.

    The dilated conv uses ``padding == dilation`` so the temporal length is
    preserved and the receptive field grows geometrically across blocks.
    """

    def __init__(
        self, width: int, dilation: int, kernel: int, dropout: float, residual: bool = True
    ) -> None:
        super().__init__()
        padding = dilation * (kernel - 1) // 2
        self.residual = residual
        self.norm = nn.BatchNorm1d(width)
        self.conv_dilated = nn.Conv1d(
            width, width, kernel_size=kernel, dilation=dilation, padding=padding
        )
        self.conv_point = nn.Conv1d(width, width, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        h = F.gelu(self.conv_dilated(h))
        h = self.conv_point(h)
        h = self.dropout(h)
        return x + h if self.residual else h


class DilatedISRegressor(nn.Module):
    """Predict the insulation score at the center of a local epigenomic window.

    Forward input:  ``coarse`` of shape ``(batch, n_tracks, length)``.
    Forward output: ``(batch,)`` insulation-score regression values.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.stem = nn.Sequential(
            nn.Conv1d(
                c.n_tracks, c.width, kernel_size=c.stem_kernel, padding=c.stem_kernel // 2
            ),
            nn.BatchNorm1d(c.width),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            DilatedResidualBlock(c.width, dilation, c.block_kernel, c.dropout, c.residual)
            for dilation in c.dilations
        )
        self.head = nn.Sequential(
            nn.Linear(2 * c.width, c.head_hidden),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.head_hidden, 1),
        )

    def forward(self, coarse: Tensor) -> Tensor:
        if coarse.dim() != 3:
            raise ValueError(f"expected (batch, tracks, length), got {tuple(coarse.shape)}")
        if coarse.shape[1] != self.config.n_tracks:
            raise ValueError(
                f"expected {self.config.n_tracks} tracks, got {coarse.shape[1]}"
            )
        h = self.stem(coarse)
        for block in self.blocks:
            h = block(h)
        center = h[:, :, h.shape[-1] // 2]
        context = h.mean(dim=-1)
        feature = torch.cat([center, context], dim=1)
        return self.head(feature).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
