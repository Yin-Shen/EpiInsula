"""Cohesin-Occupancy Insulation (COI) model.

A differentiable, INTERPRETABLE, low-capacity physical readout for cell-specific
insulation-score (IS) deviation. NO opaque encoder: the mechanism IS the model.

Two interpretable barrier forms (all coarse scale: +/-250 kb @ 1 kb, L=500, center c=250):

  cohesin_feat(x)  = sum_s softplus(a_s) * avgpool_s(RAD21)(x)   (+ optional |gradient| term)
  acc_feat(x)      = sum_s softplus(b_s) * avgpool_s(ATAC)(x)
  softplus(a_s),softplus(b_s) >= 0 -> non-negative multi-scale accumulation kernels.

  barrier_form="gate"  (COI-v1, headline multiplicative coupling):
      cohesin_potential(x) = softplus( cohesin_feat(x) + a0 )
      barrier(x)           = cohesin_potential(x) * sigmoid(g1*ATAC(x) + g0)
      -> cohesin occupancy MODULATED MULTIPLICATIVELY by accessibility.

  barrier_form="addint"  (COI-v2, accessibility also DRIVES, not only gates):
      barrier(x) = softplus( softplus(wc)*cohesin_feat + softplus(wa)*acc_feat
                             + wi*cohesin_feat*acc_feat + b0 )
      -> cohesin + accessibility occupancy with a multiplicative interaction term.

  IS_readout(c) = sum_d w_d * exp( - sum_{x in [c-d, c+d]} barrier(x) )   (isotropic
        extrusion: cross-center contact attenuated by intervening barriers; w = softmax
        over diamond half-widths d=1..wmax -> learnable effective insulation window).
  delta = is_scale * ( IS_readout(target) - IS_readout(consensus) ) ; y_hat = M0 + delta.

Consensus tracks are reconstructed in-model as (target - delta_epi), so delta is the
cell-specific change in the cohesin/accessibility insulation landscape relative to M0.

17-ch residual input [raw11 | delta_epi6]: ATAC=0, RAD21=5, dATAC=11, dRAD21=16.

Ablation switches (mechanism-drives-performance test):
  use_cohesin=False        -> cohesin_feat = 0 (no cohesin info)
  use_accessibility=False  -> accessibility removed (gate=1 and acc_feat=0)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# channel indices in the 17-ch residual input [raw(11) | delta_epi(6)]
ATAC, RAD21 = 0, 5
DATAC, DRAD21 = 11, 16


def _avgpool_same(x: torch.Tensor, k: int) -> torch.Tensor:
    """Stride-1 average pool, 'same' length (odd kernel). x: [B, L] -> [B, L]."""
    if k <= 1:
        return x
    return F.avg_pool1d(x.unsqueeze(1), kernel_size=k, stride=1, padding=k // 2).squeeze(1)


def _multiscale(x: torch.Tensor, scales, w: torch.Tensor, grad_w: torch.Tensor | None):
    """Non-negative multi-scale accumulation: sum_s w_s*avgpool_s(x) (+ grad_w*|d x|)."""
    acc = x.new_zeros(x.shape)
    for i, s in enumerate(scales):
        acc = acc + w[i] * _avgpool_same(x, s)
    if grad_w is not None:
        g = torch.abs(x[:, 2:] - x[:, :-2])
        acc = acc + grad_w * F.pad(g, (1, 1))
    return acc


def coi_barrier_readout(barrier: torch.Tensor, weight_logits: torch.Tensor, wmax: int,
                        readout: str = "exp") -> torch.Tensor:
    """Isotropic extrusion insulation from a per-position non-negative barrier landscape.

    center c = L//2; s_d = sum of barriers over the diamond [c-d, c+d]; w = softmax over d=1..wm.
      readout="exp"       : insulation = sum_d w_d * exp(-s_d)   (contact-space; can saturate).
      readout="loglinear" : insulation = - sum_d w_d * s_d       (linear in barriers; no exp
                            saturation; aligns with the log-scaled IS target).
    """
    B, L = barrier.shape
    c = L // 2
    wm = min(wmax, c, L - 1 - c)
    z = barrier.new_zeros(B, 1)
    cb = torch.cat([z, torch.cumsum(barrier, dim=1)], dim=1)        # [B, L+1], cb[i]=sum_{j<i}
    right = cb[:, c + 2:c + wm + 2]                                  # d=1..wm -> cb[c+1+d]
    left = cb[:, c - wm:c].flip(1)                                   # d=1..wm -> cb[c-d]
    s = right - left                                                # sum barriers over [c-d, c+d]
    w = torch.softmax(weight_logits[:wm], dim=0)
    if readout == "loglinear":
        return -(s * w).sum(dim=1)
    return (torch.exp(-s) * w).sum(dim=1)


class CohesinOccupancyInsulation(nn.Module):
    """Interpretable cohesin-occupancy x accessibility insulation predictor of cell-specific IS deviation."""

    def __init__(self, scales: tuple[int, ...] = (1, 7, 21), wmax: int = 150,
                 use_cohesin: bool = True, use_accessibility: bool = True,
                 use_cohesin_grad: bool = False, barrier_form: str = "gate",
                 readout: str = "exp", n_channels: int = 17):
        super().__init__()
        if barrier_form not in ("gate", "addint"):
            raise ValueError(barrier_form)
        if readout not in ("exp", "loglinear"):
            raise ValueError(readout)
        self.scales = tuple(int(s) for s in scales)
        self.wmax = int(wmax)
        self.use_cohesin = bool(use_cohesin)
        self.use_accessibility = bool(use_accessibility)
        self.use_cohesin_grad = bool(use_cohesin_grad)
        self.barrier_form = barrier_form
        self.readout = readout
        self.n_channels = int(n_channels)
        ns = len(self.scales)

        # cohesin multi-scale weights (>=0 via softplus) + optional gradient weight
        self.a_scale = nn.Parameter(torch.zeros(ns))
        self.a_grad = nn.Parameter(torch.zeros(())) if use_cohesin_grad else None
        # extrusion readout
        self.weight_logits = nn.Parameter(torch.zeros(self.wmax))
        self.is_scale = nn.Parameter(torch.tensor(1.0))

        if barrier_form == "gate":
            self.a0 = nn.Parameter(torch.tensor(-1.0))   # cohesin potential baseline
            self.g1 = nn.Parameter(torch.tensor(0.5))    # accessibility gate slope
            self.g0 = nn.Parameter(torch.tensor(0.0))    # accessibility gate bias
        else:  # addint
            self.b_scale = nn.Parameter(torch.zeros(ns))  # accessibility multi-scale weights (>=0)
            self.b_grad = nn.Parameter(torch.zeros(())) if use_cohesin_grad else None
            self.wc = nn.Parameter(torch.tensor(0.0))     # cohesin weight (>=0 via softplus)
            self.wa = nn.Parameter(torch.tensor(0.0))     # accessibility weight (>=0 via softplus)
            self.wi = nn.Parameter(torch.tensor(0.0))     # cohesin x accessibility interaction
            self.b0 = nn.Parameter(torch.tensor(-1.0))    # baseline

    # -- track extraction ---------------------------------------------------------------
    def _rad21(self, coarse, which):
        return coarse[:, RAD21] - coarse[:, DRAD21] if which == "consensus" else coarse[:, RAD21]

    def _atac(self, coarse, which):
        return coarse[:, ATAC] - coarse[:, DATAC] if which == "consensus" else coarse[:, ATAC]

    def _cohesin_feat(self, r):
        if not self.use_cohesin:
            return torch.zeros_like(r)
        gw = F.softplus(self.a_grad) if self.a_grad is not None else None
        return _multiscale(r, self.scales, F.softplus(self.a_scale), gw)

    # -- barrier ------------------------------------------------------------------------
    def barrier(self, coarse, which):
        r = self._rad21(coarse, which)
        a = self._atac(coarse, which)
        coh = self._cohesin_feat(r)
        if self.barrier_form == "gate":
            pot = F.softplus(coh + self.a0)
            gate = torch.sigmoid(self.g1 * a + self.g0) if self.use_accessibility else torch.ones_like(a)
            return pot * gate
        # addint
        if self.use_accessibility:
            gw = F.softplus(self.b_grad) if self.b_grad is not None else None
            acc = _multiscale(a, self.scales, F.softplus(self.b_scale), gw)
        else:
            acc = torch.zeros_like(a)
        z = F.softplus(self.wc) * coh + F.softplus(self.wa) * acc + self.wi * coh * acc + self.b0
        return F.softplus(z)

    def insulation(self, coarse, which):
        return coi_barrier_readout(self.barrier(coarse, which), self.weight_logits, self.wmax,
                                   readout=self.readout)

    def forward(self, fine, coarse, m0_feats, return_aux: bool = False):
        is_t = self.insulation(coarse, "target")
        is_c = self.insulation(coarse, "consensus")
        delta = self.is_scale * (is_t - is_c)
        y_hat = m0_feats[:, 0] + delta
        if return_aux:
            return y_hat, delta, {"is_target": is_t, "is_consensus": is_c, "delta": delta,
                                  "barrier_target": self.barrier(coarse, "target"),
                                  "barrier_consensus": self.barrier(coarse, "consensus")}
        return y_hat

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def readable_params(self) -> dict:
        with torch.no_grad():
            wd = torch.softmax(self.weight_logits[:self.wmax], dim=0)
            eff = float((torch.arange(1, self.wmax + 1, device=wd.device) * wd).sum())
            out = {
                "barrier_form": self.barrier_form, "readout": self.readout,
                "cohesin_scale_weights": {f"scale_{s}kb": round(float(v), 5)
                                          for s, v in zip(self.scales, F.softplus(self.a_scale).tolist())},
                "is_scale": round(float(self.is_scale), 5),
                "effective_window_kb": round(eff, 2),
            }
            if self.a_grad is not None:
                out["cohesin_grad_weight"] = round(float(F.softplus(self.a_grad)), 5)
            if self.barrier_form == "gate":
                out.update({"baseline_a0": round(float(self.a0), 5),
                            "acc_gate_slope_g1": round(float(self.g1), 5),
                            "acc_gate_bias_g0": round(float(self.g0), 5)})
            else:
                out.update({
                    "acc_scale_weights": {f"scale_{s}kb": round(float(v), 5)
                                          for s, v in zip(self.scales, F.softplus(self.b_scale).tolist())},
                    "cohesin_weight_wc": round(float(F.softplus(self.wc)), 5),
                    "accessibility_weight_wa": round(float(F.softplus(self.wa)), 5),
                    "interaction_wi": round(float(self.wi), 5),
                    "baseline_b0": round(float(self.b0), 5)})
            return out
