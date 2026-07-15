from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class Phase1FiLMBaseline(nn.Module):
    def __init__(
        self,
        n_cell_lines: int,
        n_signals: int = 5,
        hidden: int = 384,
        dropout: float = 0.15,
        n_heads: int = 6,
        n_layers: int = 4,
        per_signal_channels: int = 64,
        cell_embedding_dim: int = 16,
        use_cell_film: bool = True,
        use_positional_encoding: bool = False,
        coarse_attention_mode: str = "mean",
        include_center_token: bool = False,
        max_position_tokens: int = 512,
        use_dilated_conv: bool = False,
        dilated_layers: int = 0,
        dilated_kernel_size: int = 5,
        use_boundary_contrast: bool = False,
        use_anchor_delta: bool = False,
        use_extrusion_bottleneck: bool = False,
        use_dual_pathway: bool = False,
    ) -> None:
        super().__init__()
        per_sig = per_signal_channels
        self.use_cell_film = use_cell_film
        self.use_anchor_delta = use_anchor_delta
        self.use_extrusion_bottleneck = use_extrusion_bottleneck
        self.use_dual_pathway = use_dual_pathway
        self.use_positional_encoding = use_positional_encoding
        self.coarse_attention_mode = coarse_attention_mode
        self.include_center_token = include_center_token
        self.use_dilated_conv = use_dilated_conv
        self.use_boundary_contrast = use_boundary_contrast
        if self.coarse_attention_mode not in {"mean", "full"}:
            raise ValueError(f"unknown coarse_attention_mode: {self.coarse_attention_mode}")
        if self.use_cell_film:
            self.cell_embedding = nn.Embedding(n_cell_lines, cell_embedding_dim)
            self.film = nn.Sequential(
                nn.Linear(cell_embedding_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden * 4),
            )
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
        if self.use_positional_encoding:
            self.fine_pos = nn.Parameter(torch.zeros(1, max_position_tokens, hidden))
            self.coarse_pos = nn.Parameter(torch.zeros(1, max_position_tokens, hidden))
            nn.init.trunc_normal_(self.fine_pos, std=0.02)
            nn.init.trunc_normal_(self.coarse_pos, std=0.02)
        self.cross_attn = nn.MultiheadAttention(hidden, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(hidden)
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
        self.dilated_blocks = nn.ModuleList()
        if self.use_dilated_conv:
            for i in range(max(1, dilated_layers)):
                dilation = 2**i
                padding = dilation * (dilated_kernel_size - 1) // 2
                self.dilated_blocks.append(
                    nn.Sequential(
                        nn.Conv1d(hidden, hidden, dilated_kernel_size, padding=padding, dilation=dilation),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Conv1d(hidden, hidden, 1),
                    )
                )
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
        self.pooled_feature_dim = hidden * (4 if self.include_center_token else 3)
        if self.use_boundary_contrast:
            self.boundary_proj = nn.Sequential(
                nn.Linear(hidden * 4, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.pooled_feature_dim += hidden
        self.head = nn.Sequential(
            nn.Linear(self.pooled_feature_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 4),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden // 4, 1),
        )
        self.skip = nn.Linear(self.pooled_feature_dim, 1)
        if self.use_anchor_delta:
            # per-cell scalar gain on the deviation prediction (1.0 for unseen LOCO cells)
            self.delta_gain = nn.Embedding(n_cell_lines, 1)
            nn.init.ones_(self.delta_gain.weight)
        if self.use_extrusion_bottleneck or self.use_dual_pathway:
            # cell-specific info flows through per-position barrier beta in [0,1];
            # a shared, fixed differentiable loop-extrusion operator maps barriers -> IS.
            self.barrier_head = nn.Sequential(
                nn.Linear(hidden, hidden // 4), nn.GELU(), nn.Linear(hidden // 4, 1)
            )
            self.is_scale = nn.Parameter(torch.tensor(1.0))
            self.is_bias = nn.Parameter(torch.tensor(0.0))
        if self.use_dual_pathway:
            # per-locus gate blends CTCF/cohesin-extrusion vs free-head insulation
            # (heterogeneity-aware: CTCF-driven loci -> extrusion, accessibility-driven -> free).
            self.gate_head = nn.Linear(self.pooled_feature_dim, 1)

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

    def _apply_film(self, fine_feat, coarse_feat, cell_line_id):
        if not self.use_cell_film:
            return fine_feat, coarse_feat
        emb = self.cell_embedding(cell_line_id.long())
        gamma_f, beta_f, gamma_c, beta_c = self.film(emb).chunk(4, dim=-1)
        fine_feat = fine_feat * (1.0 + gamma_f.unsqueeze(1)) + beta_f.unsqueeze(1)
        coarse_feat = coarse_feat * (1.0 + gamma_c.unsqueeze(1)) + beta_c.unsqueeze(1)
        return fine_feat, coarse_feat

    def _tokens(self, fine_sig, coarse_sig, cell_line_id):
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
        if self.use_positional_encoding:
            if fine_feat.shape[1] > self.fine_pos.shape[1] or coarse_feat.shape[1] > self.coarse_pos.shape[1]:
                raise ValueError("encoded sequence length exceeds max_position_tokens")
            fine_feat = fine_feat + self.fine_pos[:, : fine_feat.shape[1], :]
            coarse_feat = coarse_feat + self.coarse_pos[:, : coarse_feat.shape[1], :]
        fine_feat, coarse_feat = self._apply_film(fine_feat, coarse_feat, cell_line_id)
        if self.coarse_attention_mode == "full":
            attended, _ = self.cross_attn(fine_feat, coarse_feat, coarse_feat)
        else:
            coarse_pool = coarse_feat.mean(dim=1, keepdim=True).expand_as(fine_feat)
            attended, _ = self.cross_attn(fine_feat, coarse_pool, coarse_pool)
        attended = self.cross_norm(attended + fine_feat)
        gate = self.gate(torch.cat([attended, fine_feat], dim=-1))
        fused = gate * attended + (1 - gate) * fine_feat
        for block in self.dilated_blocks:
            conv_out = block(fused.permute(0, 2, 1)).permute(0, 2, 1)
            if conv_out.shape[1] != fused.shape[1]:
                conv_out = conv_out[:, : fused.shape[1], :]
            fused = fused + conv_out
        x = self.transformer(fused)
        return x

    def _pool(self, x):
        avg_p = x.mean(dim=1)
        max_p = x.max(dim=1).values
        weights = F.softmax(self.attn_w(x), dim=1)
        attn_p = (x * weights).sum(dim=1)
        pooled = [avg_p, max_p, attn_p]
        if self.include_center_token:
            pooled.append(x[:, x.shape[1] // 2, :])
        if self.use_boundary_contrast:
            mid = max(1, x.shape[1] // 2)
            left = x[:, :mid, :]
            right = x[:, mid:, :]
            if right.shape[1] == 0:
                right = x[:, -1:, :]
            left_avg = left.mean(dim=1)
            right_avg = right.mean(dim=1)
            boundary = self.boundary_proj(torch.cat([left_avg, right_avg, left_avg - right_avg, (left_avg - right_avg).abs()], dim=-1))
            pooled.append(boundary)
        return torch.cat(pooled, dim=-1)

    def pooled_features(self, fine_sig, coarse_sig, cell_line_id):
        return self._pool(self._tokens(fine_sig, coarse_sig, cell_line_id))

    def _extrusion_is(self, x):
        beta = torch.sigmoid(self.barrier_head(x)).squeeze(-1)  # (B, L) barrier blocking in [0,1]
        cumb = torch.cumsum(beta, dim=1)
        L = beta.shape[1]
        c = L // 2
        wmax = min(c, L - 1 - c)
        contacts = []
        for d in range(1, wmax + 1):
            s = cumb[:, c + d - 1] - cumb[:, c - d]
            contacts.append(torch.exp(-s))
        contact = torch.stack(contacts, dim=1).mean(dim=1) if contacts else cumb[:, c]
        return self.is_scale * contact + self.is_bias

    def forward(self, fine_sig, coarse_sig, cell_line_id, return_features: bool = False):
        if self.use_extrusion_bottleneck:
            x = self._tokens(fine_sig, coarse_sig, cell_line_id)
            pred = self._extrusion_is(x)  # high contact -> high IS (no boundary)
            if return_features:
                return pred, x.mean(dim=1)
            return pred
        if self.use_dual_pathway:
            x = self._tokens(fine_sig, coarse_sig, cell_line_id)
            pooled = self._pool(x)
            is_free = (self.head(pooled) + self.skip(pooled)).squeeze(-1)
            is_ext = self._extrusion_is(x)
            g = torch.sigmoid(self.gate_head(pooled)).squeeze(-1)  # per-locus blend
            pred = g * is_ext + (1.0 - g) * is_free
            if return_features:
                return pred, pooled
            return pred
        pooled = self.pooled_features(fine_sig, coarse_sig, cell_line_id)
        pred = (self.head(pooled) + self.skip(pooled)).squeeze(-1)
        if self.use_anchor_delta:
            # output is the (gain-scaled) deviation delta; absolute IS = anchor + delta added downstream
            pred = pred * self.delta_gain(cell_line_id.long()).squeeze(-1)
        if return_features:
            return pred, pooled
        return pred

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def write_model_config(path: str | Path, model: Phase1FiLMBaseline, config: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "class": model.__class__.__name__,
        "parameters": model.count_parameters(),
        "config": config,
    }
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
