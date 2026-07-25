"""Same-input reimplementation of a published epigenome-to-boundary method.

CT-TADB (Chen et al., npj Systems Biology and Applications 2026,
10.1038/s41540-026-00734-y; code at github.com/Tong-Chen-ct/CT-TADB) predicts
cell-type-specific TAD boundaries with a transformer over epigenomic signal
embeddings.  It is reimplemented here so that it consumes the identical
(B, 6, 1400) window and predicts the same centre-bin insulation score as every
other method in the comparison; the architecture follows the source, the input
and target do not.  Because the original was written for a different target,
this is a task-matched reimplementation and not a reproduction of the published
method on its own task -- the manuscript states this where the comparison is
reported.  The two remaining published methods, preciseTAD and pTADS, are tree
and linear models and live in scripts/run_tree_methods.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .deep_baselines import _make_head
















# ==========================================================================
# CT-TADB family — hybrid CNN + Transformer with a broadcast epigenomic-feature
# branch. Verified against the source (Tong-Chen-ct/CT-TADB, Model.py:
# two_CNN_Transformer / transformer_block). Chen et al., npj Systems Biology and
# Applications 2026, 10.1038/s41540-026-00734-y.
# ==========================================================================
@dataclass(frozen=True)
class CTTADBConfig:
    n_tracks: int = 6
    num_kernels: int = 64        # source: num_kernels
    kernel_size: int = 9         # source: kernel_size
    num_heads: int = 4           # source: num_heads
    ff_dim: int = 32             # source: ff_dim
    conv_dropout: float = 0.3    # source: Dropout(0.3) in CNN branch
    attn_dropout: float = 0.1    # source: transformer_block dropout
    dropout: float = 0.3         # trainer-facing knob (maps to conv_dropout)
    input_len: int = 1400


class _CTTADBTransformerBlock(nn.Module):
    """Faithful to CT-TADB transformer_block: MHA(heads, key_dim=C, drop) -> Drop
    -> LayerNorm(1e-6); FFN Dense(ff_dim, relu) -> Dense(C) -> Drop -> LayerNorm.
    NOTE: the source block has NO residual connections (attention and FFN outputs
    are layer-normed directly), reproduced here for fidelity."""

    def __init__(self, dim: int, num_heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(dim, eps=1e-6)
        self.ff1 = nn.Linear(dim, ff_dim)
        self.ff2 = nn.Linear(ff_dim, dim)
        self.drop2 = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x: Tensor) -> Tensor:
        a, _ = self.attn(x, x, x, need_weights=False)
        a = self.ln1(self.drop1(a))
        f = self.ff2(torch.relu(self.ff1(a)))
        f = self.ln2(self.drop2(f))
        return f


class CTTADBStyle(nn.Module):
    """CT-TADB (npj Syst Biol Appl 2026) model family: a Conv1D branch + a
    broadcast epigenomic-feature branch, concatenated along the sequence axis,
    then a learned positional embedding, a residual-free Transformer block,
    Flatten and a Dense output. Native input = one-hot DNA sequence (CNN branch)
    + 12 histone/CTCF window-mean scalars (broadcast branch); native output =
    boundary sigmoid. Same-input adaptation (documented): our 6 tracks feed the
    CNN branch in place of DNA one-hot, and their per-window means feed the
    broadcast branch; the output is re-headed to IS regression.
    """

    def __init__(self, config: CTTADBConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or CTTADBConfig()
        K = c.num_kernels
        drop = c.conv_dropout if c.dropout is None else c.dropout
        self.cnn = nn.Sequential(
            nn.Conv1d(c.n_tracks, K, c.kernel_size), nn.ReLU(), nn.Dropout(drop),
            nn.MaxPool1d(2, 2),
            nn.Conv1d(K, K, c.kernel_size), nn.ReLU(), nn.Dropout(drop),
            nn.MaxPool1d(2, 2),
            nn.MaxPool1d(2, 2),
        )
        with torch.no_grad():
            conv_len = self.cnn(torch.zeros(1, c.n_tracks, c.input_len)).shape[-1]
        self.seq_len = conv_len + c.n_tracks
        self.pos = nn.Parameter(torch.zeros(1, self.seq_len, K))
        nn.init.normal_(self.pos, std=0.02)
        self.transformer = _CTTADBTransformerBlock(K, c.num_heads, c.ff_dim, c.attn_dropout)
        self.out = nn.Linear(self.seq_len * K, 1)
        self._K = K

    def forward(self, coarse: Tensor) -> Tensor:
        if coarse.dim() != 3 or coarse.shape[1] != self.config.n_tracks:
            raise ValueError(f"expected (B,{self.config.n_tracks},L), got {tuple(coarse.shape)}")
        x = self.cnn(coarse)                          # (B, K, conv_len)
        x = x.transpose(1, 2)                         # (B, conv_len, K)
        feat = coarse.mean(dim=2).unsqueeze(2).expand(-1, -1, self._K)  # (B, n_tracks, K)
        h = torch.cat([x, feat], dim=1)               # (B, seq_len, K)
        h = h + self.pos
        h = self.transformer(h)
        return self.out(h.flatten(1)).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)






TAD_METHOD_BASELINES: dict[str, tuple[type[nn.Module], type]] = {
    "cttadb": (CTTADBStyle, CTTADBConfig),
}
