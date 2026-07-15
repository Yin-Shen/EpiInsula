from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualScaleModel(nn.Module):
    def __init__(
        self,
        n_signals: int = 5,
        hidden: int = 256,
        dropout: float = 0.3,
        n_heads: int = 4,
        n_layers: int = 3,
        per_signal_channels: int = 48,
    ) -> None:
        super().__init__()
        per_sig = per_signal_channels
        self.fine_encoders = nn.ModuleList()
        for _ in range(n_signals):
            self.fine_encoders.append(
                nn.Sequential(
                    nn.Conv1d(1, per_sig, 7, padding=3),
                    nn.BatchNorm1d(per_sig),
                    nn.GELU(),
                    nn.Conv1d(per_sig, per_sig, 5, padding=2),
                    nn.BatchNorm1d(per_sig),
                    nn.GELU(),
                )
            )

        self.coarse_encoders = nn.ModuleList()
        for _ in range(n_signals):
            self.coarse_encoders.append(
                nn.Sequential(
                    nn.Conv1d(1, per_sig, 15, padding=7),
                    nn.BatchNorm1d(per_sig),
                    nn.GELU(),
                    nn.Conv1d(per_sig, per_sig, 7, stride=2, padding=3),
                    nn.BatchNorm1d(per_sig),
                    nn.GELU(),
                    nn.Conv1d(per_sig, per_sig, 5, stride=2, padding=2),
                    nn.BatchNorm1d(per_sig),
                    nn.GELU(),
                )
            )

        fine_ch = per_sig * n_signals
        coarse_ch = per_sig * n_signals
        self.fine_se1 = nn.Linear(fine_ch, fine_ch // 4)
        self.fine_se2 = nn.Linear(fine_ch // 4, fine_ch)
        self.coarse_se1 = nn.Linear(coarse_ch, coarse_ch // 4)
        self.coarse_se2 = nn.Linear(coarse_ch // 4, coarse_ch)
        self.fine_proj = nn.Sequential(nn.Conv1d(fine_ch, hidden, 1), nn.GELU())
        self.coarse_proj = nn.Sequential(nn.Conv1d(coarse_ch, hidden, 1), nn.GELU())
        self.fine_norm = nn.LayerNorm(hidden)
        self.coarse_norm = nn.LayerNorm(hidden)
        self.cross_attn = nn.MultiheadAttention(hidden, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(hidden)
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.attn_w = nn.Sequential(nn.Linear(hidden, hidden // 4), nn.Tanh(), nn.Linear(hidden // 4, 1))
        self.head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 4),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden // 4, 1),
        )
        self.skip = nn.Linear(hidden * 3, 1)

    def _encode_signals(self, signals, encoders, se1, se2, proj, norm):
        encoded = []
        for i, enc in enumerate(encoders):
            encoded.append(enc(signals[:, i : i + 1, :]))
        min_len = min(e.shape[2] for e in encoded)
        encoded = [e[:, :, :min_len] for e in encoded]
        x = torch.cat(encoded, dim=1)
        se = x.mean(dim=2)
        se = torch.sigmoid(se2(F.relu(se1(se))))
        x = x * se.unsqueeze(2)
        x = proj(x).permute(0, 2, 1)
        return norm(x)

    def forward(self, fine_sig, coarse_sig):
        fine_feat = self._encode_signals(
            fine_sig,
            self.fine_encoders,
            self.fine_se1,
            self.fine_se2,
            self.fine_proj,
            self.fine_norm,
        )
        coarse_feat = self._encode_signals(
            coarse_sig,
            self.coarse_encoders,
            self.coarse_se1,
            self.coarse_se2,
            self.coarse_proj,
            self.coarse_norm,
        )
        coarse_pool = coarse_feat.mean(dim=1, keepdim=True).expand_as(fine_feat)
        attended, _ = self.cross_attn(fine_feat, coarse_pool, coarse_pool)
        attended = self.cross_norm(attended + fine_feat)
        gate = self.gate(torch.cat([attended, fine_feat], dim=-1))
        fused = gate * attended + (1 - gate) * fine_feat
        x = self.transformer(fused)
        avg_p = x.mean(dim=1)
        max_p = x.max(dim=1).values
        weights = F.softmax(self.attn_w(x), dim=1)
        attn_p = (x * weights).sum(dim=1)
        pooled = torch.cat([avg_p, max_p, attn_p], dim=-1)
        return (self.head(pooled) + self.skip(pooled)).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
