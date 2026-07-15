"""Category-2 same-input reimplementations of published TAD-boundary-prediction
methods, expressed as architecture backbones over the identical ``(B, 6, 1400)``
input and predicting the center-bin insulation score (IS).

Each class is faithful to its source method's MODEL FAMILY (encoder type, mixer,
attention/recurrence), NOT to the source's original input or target. The
adaptations are deliberate and documented per class:

* input  — every method here is fed our 6 epigenomic tracks over +/-700 kb, even
  when the source natively consumed a 2D Hi-C submatrix (deepTAD) or a different
  track set (Epiphany's 5 tracks, Soibam's 14). Channel counts are simply set to
  our 6.
* output — several sources natively emit a boundary CLASS (sigmoid) or contact
  strips; here they are re-headed to a single IS regression output so that every
  method is compared on the same target under the same split. This is faithful to
  the architecture, not to the original prediction target — stated in the paper.
* weights — retrained from scratch on our data; published weights are NOT reused
  (incompatible track sets / genome build / resolution). Saved as .pt by the
  shared trainer.

Sources: Epiphany (Yang et al., Genome Biology 2023, 10.1186/s13059-023-02934-9);
deepTAD (Wang et al., Briefings in Bioinformatics 2025, 10.1093/bib/bbaf127);
CT-TADB (Chen et al., npj Systems Biology and Applications 2026,
10.1038/s41540-026-00734-y; code github Tong-Chen-ct/CT-TADB); Soibam 2021
(IEEE BIBM, 10.1109/BIBM52615.2021.9669531), retained as an additional shallow-CNN
boundary-classifier family. Per-layer hyperparameters marked INFERRED where the
source is paywalled/unstated.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .deep_baselines import _make_head


# ==========================================================================
# Epiphany family — 1D conv encoder + bidirectional LSTM long-range mixer.
# GAN discriminator dropped; contact-strip output replaced by an IS head.
# ==========================================================================
@dataclass(frozen=True)
class EpiphanyConfig:
    n_tracks: int = 6
    stem_width: int = 128
    lstm_hidden: int = 128
    dropout: float = 0.3
    head_hidden: int = 192


class EpiphanyStyle(nn.Module):
    """Epiphany (Genome Biology 2023) model family: multi-layer 1D convolutional
    encoder feeding a bidirectional LSTM, then [center || mean] pooling and an IS
    regression head. Deeper conv frontend distinguishes it from the plain single-
    conv `lstm` baseline. Adapted: 6-track input, GAN removed, IS output head.
    """

    def __init__(self, config: EpiphanyConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or EpiphanyConfig()
        w = c.stem_width
        self.encoder = nn.Sequential(
            nn.Conv1d(c.n_tracks, 64, 7, padding=3), nn.BatchNorm1d(64), nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, w, 5, padding=2), nn.BatchNorm1d(w), nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(w, w, 3, padding=1), nn.BatchNorm1d(w), nn.GELU(),
        )
        self.rnn = nn.LSTM(w, c.lstm_hidden, num_layers=1, batch_first=True,
                           bidirectional=True)
        self.head = _make_head(2 * c.lstm_hidden, c.head_hidden, c.dropout)

    def forward(self, coarse: Tensor) -> Tensor:
        if coarse.dim() != 3 or coarse.shape[1] != self.config.n_tracks:
            raise ValueError(f"expected (B,{self.config.n_tracks},L), got {tuple(coarse.shape)}")
        h = self.encoder(coarse)          # (B, w, L/4)
        h = h.transpose(1, 2)             # (B, L/4, w)
        h, _ = self.rnn(h)                # (B, L/4, 2*hidden)
        L = h.shape[1]
        feat = torch.cat([h[:, L // 2, :], h.mean(dim=1)], dim=1)
        return self.head(feat).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ==========================================================================
# deepTAD family — Conv + CBAM feature extractor + single Transformer layer.
# Native input is a 2D Hi-C submatrix; Conv2D stem adapted to Conv1D here.
# ==========================================================================
@dataclass(frozen=True)
class DeepTADConfig:
    n_tracks: int = 6
    dropout: float = 0.1
    head_dropout: float = 0.4


class _CBAM1d(nn.Module):
    """1D Convolutional Block Attention Module: channel attention (shared MLP over
    avg- and max-pooled descriptors) followed by spatial attention (conv over the
    channel-wise avg/max maps). 1D analogue of Woo et al. 2018 CBAM.
    """

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(),
                                 nn.Linear(hidden, channels))
        self.spatial = nn.Conv1d(2, 1, kernel_size=7, padding=3)

    def forward(self, x: Tensor) -> Tensor:
        avg = x.mean(dim=-1)
        mx = x.max(dim=-1).values
        ca = torch.sigmoid(self.mlp(avg) + self.mlp(mx)).unsqueeze(-1)
        x = x * ca
        avg_s = x.mean(dim=1, keepdim=True)
        mx_s = x.max(dim=1, keepdim=True).values
        sa = torch.sigmoid(self.spatial(torch.cat([avg_s, mx_s], dim=1)))
        return x * sa


class DeepTADStyle(nn.Module):
    """deepTAD (BIB 2025) model family: Conv -> CBAM -> single pre-norm Transformer
    encoder layer -> MLP head. The published Conv2D stem (10x10 Hi-C submatrix) is
    adapted to a Conv1D stem over our (6, 1400) tracks; the length axis is globally
    pooled to a 128-d token before the Transformer (equivalent of their
    flatten->Dense128 on a tiny map). Output re-headed from boundary sigmoid to IS.
    """

    def __init__(self, config: DeepTADConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or DeepTADConfig()
        self.conv = nn.Sequential(
            nn.Conv1d(c.n_tracks, 128, 3, padding=1), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 64, 3, padding=1), nn.GELU(), nn.MaxPool1d(2),
        )
        self.cbam = _CBAM1d(64)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(64, 128)
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=512, dropout=c.dropout,
            activation="gelu", batch_first=True, norm_first=True, layer_norm_eps=1e-6)
        self.transformer = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Sequential(nn.Linear(128, 128), nn.GELU(),
                                  nn.Dropout(c.head_dropout), nn.Linear(128, 1))

    def forward(self, coarse: Tensor) -> Tensor:
        if coarse.dim() != 3 or coarse.shape[1] != self.config.n_tracks:
            raise ValueError(f"expected (B,{self.config.n_tracks},L), got {tuple(coarse.shape)}")
        h = self.conv(coarse)             # (B, 64, L/4)
        h = self.cbam(h)
        h = self.pool(h).squeeze(-1)      # (B, 64)
        h = self.proj(h).unsqueeze(1)     # (B, 1, 128)
        h = self.transformer(h).squeeze(1)
        return self.head(h).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ==========================================================================
# Soibam 2021 family — shallow 4-layer 1D CNN + dense head, retained as an
# additional published boundary-classifier family. Per-layer widths INFERRED
# (paywalled).
# ==========================================================================
@dataclass(frozen=True)
class SoibamConfig:
    n_tracks: int = 6
    dropout: float = 0.3


class SoibamStyle(nn.Module):
    """Soibam 2021 (IEEE BIBM) model family: a shallow four-convolution 1D CNN with
    max-pooling and a dense head, natively a boundary binary classifier over 14
    tracks. Here: 6-track input, global-avg-pool -> dense, IS regression head.
    Per-layer hyperparameters are INFERRED (source paywalled; only 4-conv+dense,
    14-feature input, binary output are verified).
    """

    def __init__(self, config: SoibamConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or SoibamConfig()
        self.conv = nn.Sequential(
            nn.Conv1d(c.n_tracks, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(),
                                  nn.Dropout(c.dropout), nn.Linear(128, 1))

    def forward(self, coarse: Tensor) -> Tensor:
        if coarse.dim() != 3 or coarse.shape[1] != self.config.n_tracks:
            raise ValueError(f"expected (B,{self.config.n_tracks},L), got {tuple(coarse.shape)}")
        h = self.conv(coarse)
        h = self.pool(h).squeeze(-1)
        return self.head(h).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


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


# ==========================================================================
# EpiTADformer family — transformer over epigenomic signal embeddings.
# Nguyen et al., "EpiTADformer: A Transformer-Based Model for High-Resolution
# TAD Boundary Detection Using Epigenomic Signal Embeddings", bioRxiv 2026
# (10.64898/2026.01.20.700691; github.com/dozmorovlab/EpiTADformer). Native
# input is multi-track 1D epigenomic signal embeddings and the native output is
# a boundary call. Same-input adaptation (documented): our 6 tracks over
# +/-700 kb are patch-embedded into signal tokens, encoded by a multi-head
# self-attention transformer, then [center || mean] pooled and re-headed to a
# single IS regression output. Faithful to the model FAMILY (signal-embedding
# transformer encoder), NOT to the source input/target; retrained from scratch.
# ==========================================================================
@dataclass(frozen=True)
class EpiTADformerConfig:
    n_tracks: int = 6
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    ff_dim: int = 256
    patch: int = 8          # conv patch-embed stride: 1400 -> ~175 signal tokens
    dropout: float = 0.3
    head_hidden: int = 192


class EpiTADformerStyle(nn.Module):
    """EpiTADformer (bioRxiv 2026) model family: patch-embed the 1D epigenomic
    signal into tokens, add learned positional embeddings, encode with a
    multi-head self-attention transformer, then [center || mean] pool and an IS
    regression head. Adapted: 6-track input, IS regression output head; this is
    an architecture-family reimplementation, not a native reproduction.
    """

    def __init__(self, config: EpiTADformerConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or EpiTADformerConfig()
        d = c.d_model
        self.embed = nn.Sequential(
            nn.Conv1d(c.n_tracks, d, kernel_size=c.patch, stride=c.patch),
            nn.GELU(),
        )
        self.pos = nn.Parameter(torch.zeros(1, 512, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=c.n_heads, dim_feedforward=c.ff_dim,
            dropout=c.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=c.n_layers)
        self.norm = nn.LayerNorm(d)
        self.head = _make_head(d, c.head_hidden, c.dropout)  # head concatenates [center||mean] internally

    def forward(self, coarse: Tensor) -> Tensor:
        if coarse.dim() != 3 or coarse.shape[1] != self.config.n_tracks:
            raise ValueError(f"expected (B,{self.config.n_tracks},L), got {tuple(coarse.shape)}")
        h = self.embed(coarse)            # (B, d, T)
        h = h.transpose(1, 2)             # (B, T, d)
        T = h.shape[1]
        if T > self.pos.shape[1]:
            raise ValueError(f"sequence {T} exceeds positional table {self.pos.shape[1]}")
        h = h + self.pos[:, :T, :]
        h = self.norm(self.encoder(h))    # (B, T, d)
        feat = torch.cat([h[:, T // 2, :], h.mean(dim=1)], dim=1)
        return self.head(feat).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


TAD_METHOD_BASELINES: dict[str, tuple[type[nn.Module], type]] = {
    "epiphany": (EpiphanyStyle, EpiphanyConfig),
    "deeptad": (DeepTADStyle, DeepTADConfig),
    "soibam": (SoibamStyle, SoibamConfig),
    "ct_tadb": (CTTADBStyle, CTTADBConfig),
    "epitadformer": (EpiTADformerStyle, EpiTADformerConfig),
}
