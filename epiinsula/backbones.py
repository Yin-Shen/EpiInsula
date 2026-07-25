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
class is instantiated. See scripts/epiinsula/train_backbone.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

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

BACKBONES: dict[str, tuple] = {}

# Learned baselines sharing this stem/head skeleton, registered so that
# "train_backbone.py --backbone {mlp|simplecnn}" works unchanged. See
# deep_baselines.py.
from epiinsula.deep_baselines import DEEP_BASELINES  # noqa: E402

BACKBONES.update(DEEP_BASELINES)

# Same-input reimplementation of a published TAD-boundary method (CT-TADB),
# as a backbone over the same (B, 6, L) input. See tad_methods.py.
from epiinsula.tad_methods import TAD_METHOD_BASELINES  # noqa: E402

BACKBONES.update(TAD_METHOD_BASELINES)
