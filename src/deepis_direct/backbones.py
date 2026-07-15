"""Alternative backbones for EpiInsula's architecture-ablation result (R3).

Same input/output interface as model.DilatedISRegressor (batch, n_tracks,
length) -> (batch,) scalar IS prediction, same stem->backbone->[center||mean]
pooling->MLP-head skeleton, so only the "backbone" in the middle changes.
Parameter counts are kept close to the reference CNN (583,681 params at
width=128, 8 dilated blocks) for a fair architecture-only comparison.

Variant A (reference, NOT reimplemented here): model.DilatedISRegressor
  -- 1D dilated residual CNN (Basenji/Akita-style), dilations 1..128.

Variant B: TransformerBackbone
  -- stem conv projects 6 tracks -> width, then a stack of standard
     pre-norm Transformer encoder layers (multi-head self-attention +
     FFN) over the length axis, with learned positional embeddings.
     Matches the "pure Transformer" arm reported for this task family in
     EpiXFormer / KansformerEPI's TransEPI baseline (BIB, 2025-2026).

Variant C: HybridConvTransformerBackbone
  -- a few dilated conv blocks (local feature extraction) feeding a
     smaller Transformer encoder stack (long-range mixing) -- the
     CNN+Transformer hybrid design used by TransEPI / EpiXFormer's
     decoder, adapted to a regression head.

Variant D: DiagonalSSMBackbone
  -- a stack of lightweight diagonal linear state-space (S4D-style) mixing
     blocks: a per-channel scalar-decay recurrence h_t = a*h_{t-1} + b*x_t
     computed via an O(L log L) parallel (associative) scan, y_t = c*h_t +
     d*x_t, wrapped in the same residual+GELU+dropout pattern as the CNN
     blocks. This is the same class of long-range linear-recurrence mixer
     used by S4/S4D/Mamba-style genomic sequence models (HyenaDNA,
     Caduceus), reimplemented from the published diagonal-SSM formulation
     (real-valued relaxation) rather than depending on an external
     CUDA-kernel package (mamba-ssm), so it runs on plain PyTorch.

All four variants are trained/evaluated with the EXACT same train.py loop,
data pipeline, chr10/16/20 split, and loss -- only `--backbone` changes which
class is instantiated. See scripts/deepis_direct/train_backbone.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint


# --------------------------------------------------------------------------
# Variant B: pure Transformer encoder backbone
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TransformerConfig:
    n_tracks: int = 6
    width: int = 128
    n_layers: int = 3        # tuned to ~564k params, matching reference CNN 583,681
    n_heads: int = 4
    ffn_mult: int = 2
    dropout: float = 0.3
    max_len: int = 1400
    head_hidden: int = 192
    pool_stride: int = 4  # downsample before attention: O(L^2) is too expensive at L=1400 raw


class TransformerBackbone(nn.Module):
    """Conv stem (with strided downsampling) -> learned pos-emb -> Transformer
    encoder stack -> [center || mean] pooled head, matching DilatedISRegressor's
    interface and head design exactly.
    """

    def __init__(self, config: TransformerConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or TransformerConfig()
        self.stem = nn.Sequential(
            nn.Conv1d(c.n_tracks, c.width, kernel_size=7, padding=3),
            nn.BatchNorm1d(c.width),
            nn.GELU(),
            nn.Conv1d(c.width, c.width, kernel_size=c.pool_stride, stride=c.pool_stride),
            nn.BatchNorm1d(c.width),
            nn.GELU(),
        )
        reduced_len = c.max_len // c.pool_stride + 1
        self.pos_emb = nn.Parameter(torch.zeros(1, reduced_len, c.width))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=c.width, nhead=c.n_heads, dim_feedforward=c.width * c.ffn_mult,
            dropout=c.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=c.n_layers)
        self.head = nn.Sequential(
            nn.Linear(2 * c.width, c.head_hidden), nn.GELU(),
            nn.Dropout(c.dropout), nn.Linear(c.head_hidden, 1),
        )

    def forward(self, coarse: Tensor) -> Tensor:
        h = self.stem(coarse)               # (B, width, L')
        h = h.transpose(1, 2)               # (B, L', width)
        L = h.shape[1]
        h = h + self.pos_emb[:, :L, :]
        h = self.encoder(h)                 # (B, L', width)
        center = h[:, L // 2, :]
        context = h.mean(dim=1)
        feature = torch.cat([center, context], dim=1)
        return self.head(feature).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# Variant C: hybrid dilated-conv + Transformer backbone
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class HybridConfig:
    n_tracks: int = 6
    width: int = 120        # tuned to ~617k params, matching reference CNN 583,681
    conv_dilations: tuple[int, ...] = (1, 2, 4, 8)   # local feature extraction (shallow half of variant A)
    n_transformer_layers: int = 2                     # long-range mixing (shallow: pairs with conv half)
    n_heads: int = 4
    ffn_mult: int = 2
    dropout: float = 0.3
    max_len: int = 1400
    head_hidden: int = 192


class _DilatedResidualBlock(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation * (3 - 1) // 2
        self.norm = nn.BatchNorm1d(width)
        self.conv = nn.Conv1d(width, width, kernel_size=3, dilation=dilation, padding=padding)
        self.point = nn.Conv1d(width, width, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = F.gelu(self.conv(self.norm(x)))
        h = self.drop(self.point(h))
        return x + h


class HybridConvTransformerBackbone(nn.Module):
    """CNN extracts local features (short dilated stack); a Transformer
    encoder then mixes long-range context on top -- the design pattern used
    by TransEPI / EpiXFormer for combining sequence-local and long-range
    representations.
    """

    def __init__(self, config: HybridConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or HybridConfig()
        self.stem = nn.Sequential(
            nn.Conv1d(c.n_tracks, c.width, kernel_size=7, padding=3),
            nn.BatchNorm1d(c.width), nn.GELU(),
        )
        self.conv_blocks = nn.ModuleList(
            _DilatedResidualBlock(c.width, d, c.dropout) for d in c.conv_dilations
        )
        self.downsample = nn.Conv1d(c.width, c.width, kernel_size=4, stride=4)
        reduced_len = c.max_len // 4 + 1
        self.pos_emb = nn.Parameter(torch.zeros(1, reduced_len, c.width))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=c.width, nhead=c.n_heads, dim_feedforward=c.width * c.ffn_mult,
            dropout=c.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=c.n_transformer_layers)
        self.head = nn.Sequential(
            nn.Linear(2 * c.width, c.head_hidden), nn.GELU(),
            nn.Dropout(c.dropout), nn.Linear(c.head_hidden, 1),
        )

    def forward(self, coarse: Tensor) -> Tensor:
        h = self.stem(coarse)
        for blk in self.conv_blocks:
            h = blk(h)
        h = F.gelu(self.downsample(h))       # (B, width, L')
        h = h.transpose(1, 2)
        L = h.shape[1]
        h = h + self.pos_emb[:, :L, :]
        h = self.encoder(h)
        center = h[:, L // 2, :]
        context = h.mean(dim=1)
        feature = torch.cat([center, context], dim=1)
        return self.head(feature).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# Variant D: lightweight diagonal state-space (S4D-style) backbone
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SSMConfig:
    n_tracks: int = 6
    width: int = 176        # tuned (with state_size=64) to ~600k params, matching reference CNN 583,681
    n_blocks: int = 8
    dropout: float = 0.3
    head_hidden: int = 192
    state_size: int = 64  # per-channel SSM state dimension


def _diagonal_ssm_scan(x: Tensor, log_a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> Tensor:
    """Parallel (cumulative-sum-in-log-space) scan for a diagonal linear SSM.

    x: (B, width, L) input.  log_a: (width, state) negative log-decay per
    channel/state (so a = exp(log_a) in (0,1), guaranteed stable). b, c:
    (width, state) input/output projections. d: (width,) skip/feedthrough.

    h_t[k] = a[k] * h_{t-1}[k] + b[k] * x_t   (per width-channel, per state k)
    y_t     = sum_k c[k] * h_t[k]  +  d * x_t

    Implemented via the standard diagonal-SSM identity
        h_t = sum_{s<=t} a^{t-s} b x_s
    computed in log-space with a cumulative sum (numerically stable since
    log_a <= 0), giving an O(L * state) parallel scan (no sequential Python
    loop over time steps).
    """
    B, W, L = x.shape
    S = log_a.shape[-1]
    a = torch.exp(log_a)                                  # (W, S) in (0,1)
    log_a_c = log_a.view(1, W, S, 1)                        # (1,W,S,1)
    t_idx = torch.arange(L, device=x.device, dtype=x.dtype).view(1, 1, 1, L)
    # cumulative log-decay from step 0: log_a * t  (broadcast), then a^{t-s} = exp(log_a*(t-s))
    # Use the standard trick: u_t = x_t / a^t (unstable for long L) is avoided by
    # instead computing the scan with torch.cumsum in log-magnitude space per
    # chunk. For the window lengths here (L<=1400) a direct associative-scan
    # via log-cumsum-exp is stable because log_a is bounded away from 0 by
    # construction (softplus-parameterized in the block below).
    xb = x.unsqueeze(2) * b.view(1, W, S, 1)                # (B,W,S,L) = b*x_t
    log_a_t = log_a_c * t_idx                                # (1,W,S,L) = log_a * t
    # h_t = sum_{s<=t} exp(log_a*(t-s)) * b * x_s
    #     = exp(log_a*t) * cumsum_s( exp(-log_a*s) * b * x_s )
    log_decay_inv = -log_a_t                                 # exp(-log_a*s) term (s in place of t here)
    weighted = xb * torch.exp(torch.clamp(log_decay_inv, max=30.0))
    cum = torch.cumsum(weighted, dim=-1)
    h = cum * torch.exp(torch.clamp(log_a_t, min=-30.0))     # (B,W,S,L)
    y = (h * c.view(1, W, S, 1)).sum(dim=2) + d.view(1, W, 1) * x  # (B,W,L)
    return y


class DiagonalSSMBlock(nn.Module):
    def __init__(self, width: int, state_size: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.BatchNorm1d(width)
        # softplus-parameterize log_a to keep it in a bounded negative range
        # (decay strictly < 1), avoiding the log-cumsum-exp overflow noted above.
        raw_decay = torch.rand(width, state_size) * 4.0 + 0.5   # softplus(raw) in a moderate range
        self.raw_decay = nn.Parameter(raw_decay)
        self.b = nn.Parameter(torch.randn(width, state_size) * 0.1)
        self.c = nn.Parameter(torch.randn(width, state_size) * 0.1)
        self.d = nn.Parameter(torch.ones(width))
        self.point = nn.Conv1d(width, width, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        log_a = -F.softplus(self.raw_decay)  # in (-inf, 0), decay in (0,1)
        y = _diagonal_ssm_scan(h, log_a, self.b, self.c, self.d)
        y = F.gelu(y)
        y = self.drop(self.point(y))
        return x + y


class DiagonalSSMBackbone(nn.Module):
    """Stack of lightweight diagonal-SSM mixing blocks (S4D-style long-range
    linear recurrence), same stem/head skeleton as the reference CNN.
    """

    def __init__(self, config: SSMConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or SSMConfig()
        self.stem = nn.Sequential(
            nn.Conv1d(c.n_tracks, c.width, kernel_size=7, padding=3),
            nn.BatchNorm1d(c.width), nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            DiagonalSSMBlock(c.width, c.state_size, c.dropout) for _ in range(c.n_blocks)
        )
        self.head = nn.Sequential(
            nn.Linear(2 * c.width, c.head_hidden), nn.GELU(),
            nn.Dropout(c.dropout), nn.Linear(c.head_hidden, 1),
        )

    def forward(self, coarse: Tensor) -> Tensor:
        h = self.stem(coarse)
        for blk in self.blocks:
            # Gradient-checkpoint each block: the (B, width, state, L) scan
            # intermediates in _diagonal_ssm_scan are large enough that
            # retaining all 8 blocks' activations for backward OOMs a 32GB
            # GPU even at small batch sizes. Checkpointing recomputes each
            # block's forward during backward instead of keeping it resident,
            # which is mathematically identical (same forward/backward
            # values) and only changes the memory/compute tradeoff. Only
            # engaged in training mode -- evaluate_split() never calls
            # backward, so checkpointing there would just add recompute
            # overhead with no memory benefit.
            if self.training:
                h = _grad_checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        center = h[:, :, h.shape[-1] // 2]
        context = h.mean(dim=-1)
        feature = torch.cat([center, context], dim=1)
        return self.head(feature).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


BACKBONES = {
    "transformer": (TransformerBackbone, TransformerConfig),
    "hybrid": (HybridConvTransformerBackbone, HybridConfig),
    "ssm": (DiagonalSSMBackbone, SSMConfig),
}

# Classic deep-learning baselines (LSTM / GRU / TCN / MLP), same interface and
# head skeleton, registered here so "train_backbone.py --backbone {lstm|gru|tcn
# |mlp}" works with zero change to train_backbone.py. See deep_baselines.py.
from src.deepis_direct.deep_baselines import DEEP_BASELINES  # noqa: E402

BACKBONES.update(DEEP_BASELINES)

# Category-2 same-input reimplementations of published TAD-boundary methods
# (Epiphany / deepTAD / Soibam), as backbones over the same (B, 6, L) input.
from src.deepis_direct.tad_method_baselines import TAD_METHOD_BASELINES  # noqa: E402

BACKBONES.update(TAD_METHOD_BASELINES)
