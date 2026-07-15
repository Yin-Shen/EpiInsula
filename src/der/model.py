"""Directional Extrusion Residual (DER) model.

Input (19 channels, fine [.,19,100] and coarse [.,19,500]):
  0..10  raw target tracks  (ATAC,CTCF,H3K4me1,H3K4me3,H3K27ac,RAD21,SEQ_A,C,G,T,CpG)
  11..16 delta_epi = target - source_consensus (dATAC,dCTCF,dH3K4me1,dH3K4me3,dH3K27ac,dRAD21)
  17,18  CTCF motif orientation (CTCF_FWD, CTCF_REV) -- cell-invariant (consensus == target)

The barrier encoder reads ONLY the mechanistic channels (CTCF, RAD21, ATAC + motif
orientation) at the COARSE (+/-250kb @ 1kb) scale -- the scale that governs TAD insulation
-- and emits per-position directional barrier occupancies (beta_fwd, beta_rev) in [0,1].
A fixed differentiable extrusion operator turns barriers into an insulation readout. The
predicted deviation is delta = IS(target barriers) - IS(consensus barriers); y_hat = M0 + delta.
"""
from __future__ import annotations

import torch
import torch.nn as nn

# channel indices in the 19-ch DER input [raw11 | delta_epi6 | motif2]
ATAC, CTCF, H3K27AC, RAD21 = 0, 1, 4, 5
DATAC, DCTCF, DH3K27AC, DRAD21 = 11, 12, 15, 16
MFWD, MREV = 17, 18
# mechanistic channels feeding the barrier encoder (interpretable inputs only): accessibility,
# CTCF + cohesin occupancy, active mark H3K27ac, and CTCF motif orientation.
MECH = ((ATAC, DATAC), (CTCF, DCTCF), (H3K27AC, DH3K27AC), (RAD21, DRAD21))
MOTIF = (MFWD, MREV)
N_MECH = len(MECH) + len(MOTIF)  # 6


class BarrierEncoder(nn.Module):
    """Shallow conv: per-position mechanistic channels -> (beta_fwd, beta_rev) in [0,1].

    Deliberately shallow and local so barrier occupancy stays a faithful, interpretable
    function of CTCF/cohesin/orientation (not an opaque deep feature). Bias init makes
    barriers sparse (near 0) in TAD interiors at start.
    """

    def __init__(self, in_ch: int = 5, hidden: int = 32, layers: int = 2, k: int = 5,
                 init_bias: float = -2.0):
        super().__init__()
        body = []
        chs = [in_ch] + [hidden] * layers
        for i in range(layers):
            body += [nn.Conv1d(chs[i], chs[i + 1], k, padding=k // 2), nn.GELU()]
        self.body = nn.Sequential(*body)
        self.head = nn.Conv1d(hidden, 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, init_bias)

    def forward(self, mech: torch.Tensor):
        h = self.body(mech)
        beta = torch.sigmoid(self.head(h))  # [B,2,L]
        return beta[:, 0, :], beta[:, 1, :]  # fwd, rev  [B,L]


def extrusion_contact(beta_fwd: torch.Tensor, beta_rev: torch.Tensor,
                      directional: bool = True, wmax: int | None = None,
                      weight_logits: torch.Tensor | None = None,
                      readout: str = "exp") -> torch.Tensor:
    """Cross-center contact in the insulation diamond, attenuated by intervening barriers.
    Lower contact -> stronger boundary -> lower insulation.

    directional: cross-center contact at flank distance d is blocked by FORWARD barriers on
    the left arm [c-d, c-1] and REVERSE barriers on the right arm [c+1, c+d] (the convergent
    CTCF configuration). isotropic: total (fwd+rev) barriers over [c-d, c+d].

    weight_logits: optional learnable per-distance logits; the insulation is a softmax-weighted
    average of contacts over distances (learns the effective insulation window). Else uniform mean.
    """
    B, L = beta_fwd.shape
    c = L // 2
    wm = min(c, L - 1 - c)
    if wmax is not None:
        wm = min(wm, int(wmax))
    z = beta_fwd.new_zeros(B, 1)
    if directional:
        cf = torch.cat([z, torch.cumsum(beta_fwd, dim=1)], dim=1)  # [B,L+1], cf[:,i]=sum_{j<i}
        cr = torch.cat([z, torch.cumsum(beta_rev, dim=1)], dim=1)
        left = cf[:, c:c + 1] - cf[:, c - wm:c].flip(1)            # sum fwd over [c-d, c-1]
        right = cr[:, c + 2:c + wm + 2] - cr[:, c + 1:c + 2]       # sum rev over [c+1, c+d]
        s = left + right
    else:
        bt = beta_fwd + beta_rev
        cb = torch.cat([z, torch.cumsum(bt, dim=1)], dim=1)
        s = cb[:, c + 2:c + wm + 2] - cb[:, c - wm:c].flip(1)      # sum over [c-d, c+d]
    # readout='exp': insulation ~ weighted-mean cross-center contact (mean exp(-s)).
    # readout='loglinear': insulation ~ -weighted-mean barrier sum (log of geometric-mean
    #   contact); linear in barriers, no exp saturation -- aligns with the log-scaled IS target.
    val = torch.exp(-s) if readout == "exp" else -s
    if weight_logits is not None:
        w = torch.softmax(weight_logits[:wm], dim=0)
        return (val * w).sum(dim=1)
    return val.mean(dim=1)


class DirectionalExtrusionResidual(nn.Module):
    def __init__(self, directional: bool = True, consensus_differential: bool = True,
                 barrier_input: str = "mechanistic", barrier_hidden: int = 32,
                 barrier_layers: int = 2, wmax_coarse: int | None = 150,
                 use_free_residual: bool = False, free_hidden: int = 96,
                 readout: str = "exp", mech_set: str = "full", n_channels: int = 19):
        super().__init__()
        if barrier_input not in ("mechanistic", "encoder"):
            raise ValueError(barrier_input)
        if readout not in ("exp", "loglinear"):
            raise ValueError(readout)
        if mech_set not in ("full", "ctcf_cohesin"):
            raise ValueError(mech_set)
        self.directional = directional
        self.consensus_differential = consensus_differential
        self.barrier_input = barrier_input
        self.readout = readout
        self.mech_set = mech_set  # 'full'=ATAC,CTCF,RAD21,H3K27ac,motif(6); 'ctcf_cohesin'=CTCF,RAD21,motif(4)
        self.wmax = wmax_coarse
        self.use_free_residual = use_free_residual
        self.n_channels = n_channels

        in_ch = N_MECH if mech_set == "full" else 4  # 6 (full) or 4 (CTCF,RAD21,FWD,REV)
        if barrier_input == "encoder":
            # deeper encoder over ALL channels (ablation: barriers from opaque features)
            self.pre = nn.Sequential(
                nn.Conv1d(n_channels, 64, 7, padding=3), nn.GELU(),
                nn.Conv1d(64, 64, 5, padding=2), nn.GELU())
            in_ch = 64
        self.barrier = BarrierEncoder(in_ch=in_ch, hidden=barrier_hidden, layers=barrier_layers)
        self.is_scale = nn.Parameter(torch.tensor(1.0))
        self.is_bias = nn.Parameter(torch.tensor(0.0))
        # learnable insulation-window weighting over diamond distances (interpretable: the
        # effective insulation scale the model uses)
        self.weight_logits = nn.Parameter(torch.zeros(int(wmax_coarse) if wmax_coarse else 249))

        if use_free_residual:
            self.free = nn.Sequential(
                nn.Conv1d(n_channels, free_hidden, 7, padding=3), nn.GELU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                nn.Linear(free_hidden, free_hidden), nn.GELU(),
                nn.Linear(free_hidden, 1))
            self.free_gate = nn.Parameter(torch.tensor(-3.0))  # starts ~0, learns to open

    def _mech(self, coarse: torch.Tensor, which: str) -> torch.Tensor:
        if which == "consensus":
            atac = coarse[:, ATAC] - coarse[:, DATAC]
            ctcf = coarse[:, CTCF] - coarse[:, DCTCF]
            h27 = coarse[:, H3K27AC] - coarse[:, DH3K27AC]
            rad21 = coarse[:, RAD21] - coarse[:, DRAD21]
        else:
            atac, ctcf, h27, rad21 = (coarse[:, ATAC], coarse[:, CTCF],
                                      coarse[:, H3K27AC], coarse[:, RAD21])
        fwd, rev = coarse[:, MFWD], coarse[:, MREV]
        if self.mech_set == "ctcf_cohesin":
            return torch.stack([ctcf, rad21, fwd, rev], dim=1)  # [B,4,Lc] pure CTCF/cohesin
        return torch.stack([atac, ctcf, rad21, h27, fwd, rev], dim=1)  # [B,6,Lc]

    def _insulation(self, coarse: torch.Tensor, which: str):
        mech = self._mech(coarse, which)
        if self.barrier_input == "encoder":
            mech = self.pre(coarse) if which == "target" else self.pre(self._consensus_full(coarse))
        bf, br = self.barrier(mech)
        contact = extrusion_contact(bf, br, self.directional, self.wmax, self.weight_logits,
                                    self.readout)
        return self.is_scale * contact + self.is_bias, (bf, br)

    def _consensus_full(self, coarse: torch.Tensor) -> torch.Tensor:
        c = coarse.clone()
        c[:, ATAC] = coarse[:, ATAC] - coarse[:, DATAC]
        c[:, CTCF] = coarse[:, CTCF] - coarse[:, DCTCF]
        c[:, H3K27AC] = coarse[:, H3K27AC] - coarse[:, DH3K27AC]
        c[:, RAD21] = coarse[:, RAD21] - coarse[:, DRAD21]
        return c

    def forward(self, fine: torch.Tensor, coarse: torch.Tensor, m0_feats: torch.Tensor,
                return_aux: bool = False):
        is_t, bt = self._insulation(coarse, "target")
        if self.consensus_differential:
            is_c, bc = self._insulation(coarse, "consensus")
            delta = is_t - is_c
        else:
            delta = is_t
            bc = None
        if self.use_free_residual:
            delta = delta + torch.sigmoid(self.free_gate) * self.free(coarse).squeeze(-1)
        y_hat = m0_feats[:, 0] + delta
        if return_aux:
            return y_hat, delta, {"barrier_target": bt, "barrier_consensus": bc}
        return y_hat

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
