"""Mechanistic raw-IS model with an explicit occupancy/loading/velocity bottleneck."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# coarse input: raw 11 | delta epigenomic 6 | motif forward/reverse 2
ATAC, CTCF, H3K27AC, RAD21 = 0, 1, 4, 5
DATAC, DCTCF, DH3K27AC, DRAD21 = 11, 12, 15, 16
MOTIF_FWD, MOTIF_REV = 17, 18


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


def _positive(parameter: torch.Tensor) -> torch.Tensor:
    return F.softplus(parameter)


class MechanisticInsulationModel(nn.Module):
    """All predictive information passes through interpretable extrusion states.

    The model has no unrestricted residual head.  Frozen Borzoi features can only
    modify sequence-dependent CTCF barrier propensity.  ATAC/H3K27ac can only
    modify cohesin loading/velocity.  Raw target and source-consensus states use
    the same parameters and extrusion operator.
    """

    def __init__(
        self,
        *,
        sequence_channels: int = 33,
        sequence_hidden: int = 32,
        max_distance_kb: int = 100,
        use_fm_embedding: bool = True,
        use_fm_ctcf_prior: bool = True,
        directional: bool = True,
        use_rad21: bool = True,
        use_accessibility_dynamics: bool = True,
        consensus_differential: bool = True,
    ):
        super().__init__()
        if sequence_channels < 2:
            raise ValueError("sequence companion must contain embeddings + CTCF prior")
        self.sequence_channels = int(sequence_channels)
        self.embedding_channels = sequence_channels - 1
        self.sequence_hidden = int(sequence_hidden)
        self.max_distance = int(max_distance_kb)
        self.use_fm_embedding = bool(use_fm_embedding)
        self.use_fm_ctcf_prior = bool(use_fm_ctcf_prior)
        self.directional = bool(directional)
        self.use_rad21 = bool(use_rad21)
        self.use_accessibility_dynamics = bool(use_accessibility_dynamics)
        self.consensus_differential = bool(consensus_differential)

        if self.use_fm_embedding:
            self.sequence_norm = nn.LayerNorm(self.embedding_channels)
            sequence_outputs = 3 if self.directional else 1
            self.sequence_to_barrier = nn.Sequential(
                nn.Conv1d(
                    self.embedding_channels,
                    self.sequence_hidden,
                    kernel_size=5,
                    padding=2,
                ),
                nn.GELU(),
                nn.Conv1d(
                    self.sequence_hidden,
                    sequence_outputs,
                    kernel_size=5,
                    padding=2,
                ),
            )
            for module in self.sequence_to_barrier.modules():
                if isinstance(module, nn.Conv1d):
                    nn.init.normal_(module.weight, mean=0.0, std=0.01)
                    nn.init.zeros_(module.bias)

        self.bind_bias = nn.Parameter(torch.tensor(-3.0))
        if self.use_rad21:
            self.rad21_bias = nn.Parameter(torch.tensor(-1.0))
        self.loading_bias = nn.Parameter(torch.tensor(0.0))
        self.velocity_bias = nn.Parameter(torch.tensor(0.0))

        self.w_ctcf = nn.Parameter(torch.tensor(_inverse_softplus(1.0)))
        if self.use_fm_ctcf_prior:
            self.w_seq_ctcf = nn.Parameter(torch.tensor(_inverse_softplus(0.5)))
        if self.use_rad21:
            self.w_rad21_barrier = nn.Parameter(torch.tensor(_inverse_softplus(1.0)))
            self.w_loading_rad21 = nn.Parameter(torch.tensor(_inverse_softplus(0.5)))
            self.w_velocity_rad21 = nn.Parameter(torch.tensor(_inverse_softplus(0.1)))
        if self.use_accessibility_dynamics:
            self.w_loading_atac = nn.Parameter(torch.tensor(_inverse_softplus(0.5)))
            self.w_loading_h27 = nn.Parameter(torch.tensor(_inverse_softplus(0.25)))
            self.w_slow_atac = nn.Parameter(torch.tensor(_inverse_softplus(0.1)))
            self.w_slow_h27 = nn.Parameter(torch.tensor(_inverse_softplus(0.1)))
        if self.directional:
            self.motif_gain = nn.Parameter(torch.tensor(_inverse_softplus(20.0)))

        self.barrier_scale = nn.Parameter(torch.tensor(_inverse_softplus(0.1)))
        self.distance_scale = nn.Parameter(torch.tensor(_inverse_softplus(1.0)))
        self.delta_scale = nn.Parameter(torch.tensor(_inverse_softplus(1.0)))
        self.distance_logits = nn.Parameter(torch.zeros(self.max_distance))

    def _signals(self, coarse: torch.Tensor, state: str) -> dict[str, torch.Tensor]:
        if state == "target":
            atac = coarse[:, ATAC]
            ctcf = coarse[:, CTCF]
            h27 = coarse[:, H3K27AC]
            rad21 = coarse[:, RAD21]
        elif state == "consensus":
            atac = coarse[:, ATAC] - coarse[:, DATAC]
            ctcf = coarse[:, CTCF] - coarse[:, DCTCF]
            h27 = coarse[:, H3K27AC] - coarse[:, DH3K27AC]
            rad21 = coarse[:, RAD21] - coarse[:, DRAD21]
        else:
            raise ValueError(state)
        return {"atac": atac, "ctcf": ctcf, "h27": h27, "rad21": rad21}

    def _state(
        self, coarse: torch.Tensor, sequence: torch.Tensor, state: str
    ) -> dict[str, torch.Tensor]:
        signals = self._signals(coarse, state)
        motif = coarse[:, [MOTIF_FWD, MOTIF_REV]]

        embedding = sequence[:, : self.embedding_channels]
        ctcf_prior = torch.log1p(torch.clamp_min(sequence[:, -1], 0.0))
        if self.use_fm_embedding:
            normalized = self.sequence_norm(embedding.transpose(1, 2)).transpose(1, 2)
            sequence_effect = self.sequence_to_barrier(normalized)
            common_sequence = sequence_effect[:, 0]
            direction_sequence = (
                sequence_effect[:, 1:3]
                if self.directional
                else torch.zeros_like(motif)
            )
        else:
            common_sequence = torch.zeros_like(signals["ctcf"])
            direction_sequence = torch.zeros_like(motif)
        if self.use_fm_ctcf_prior:
            prior_term = _positive(self.w_seq_ctcf) * ctcf_prior
        else:
            prior_term = torch.zeros_like(signals["ctcf"])

        if self.directional:
            orientation_logits = (
                _positive(self.motif_gain) * motif + direction_sequence
            )
            orientation = torch.softmax(orientation_logits, dim=1)
        else:
            orientation = torch.full_like(motif, 0.5)
        binding = torch.sigmoid(
            self.bind_bias
            + _positive(self.w_ctcf) * signals["ctcf"]
            + prior_term
            + common_sequence
        )

        if self.use_rad21:
            rad21_gate = torch.sigmoid(
                self.rad21_bias
                + _positive(self.w_rad21_barrier) * signals["rad21"]
            )
            loading_rad21 = _positive(self.w_loading_rad21) * signals["rad21"]
            velocity_rad21 = _positive(self.w_velocity_rad21) * signals["rad21"]
        else:
            rad21_gate = torch.ones_like(binding)
            loading_rad21 = torch.zeros_like(binding)
            velocity_rad21 = torch.zeros_like(binding)

        barriers = binding.unsqueeze(1) * rad21_gate.unsqueeze(1) * orientation

        if self.use_accessibility_dynamics:
            loading_active = (
                _positive(self.w_loading_atac) * signals["atac"]
                + _positive(self.w_loading_h27) * signals["h27"]
            )
            slowing = (
                _positive(self.w_slow_atac) * signals["atac"]
                + _positive(self.w_slow_h27) * signals["h27"]
            )
        else:
            loading_active = torch.zeros_like(binding)
            slowing = torch.zeros_like(binding)

        loading = F.softplus(self.loading_bias + loading_rad21 + loading_active)
        velocity = 10.0 + F.softplus(
            self.velocity_bias + velocity_rad21 - slowing
        )
        return {
            "binding": binding,
            "rad21_gate": rad21_gate,
            "barrier_fwd": barriers[:, 0],
            "barrier_rev": barriers[:, 1],
            "loading": loading,
            "velocity": velocity,
            "orientation": orientation,
        }

    def _operator(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        fwd = state["barrier_fwd"]
        rev = state["barrier_rev"]
        loading = state["loading"]
        velocity = state["velocity"]
        batch, length = fwd.shape
        center = length // 2
        distance_n = min(self.max_distance, center, length - center - 1)
        distances = torch.arange(
            1, distance_n + 1, device=fwd.device, dtype=torch.long
        )
        zero = fwd.new_zeros(batch, 1)

        def prefix(values: torch.Tensor) -> torch.Tensor:
            return torch.cat([zero, torch.cumsum(values, dim=1)], dim=1)

        pf, pr = prefix(fwd), prefix(rev)
        pload, pvelocity = prefix(loading), prefix(velocity)
        left_fwd = pf[:, center: center + 1] - pf[:, center - distances]
        right_rev = (
            pr[:, center + distances + 1] - pr[:, center + 1: center + 2]
        )
        if self.directional:
            barrier_cost = left_fwd + right_rev
        else:
            total = fwd + rev
            pt = prefix(total)
            barrier_cost = (
                pt[:, center + distances + 1] - pt[:, center - distances]
            )

        denom = distances.to(fwd.dtype).unsqueeze(0)
        left_loading = (
            pload[:, center: center + 1] - pload[:, center - distances]
        ) / denom
        right_loading = (
            pload[:, center + distances + 1]
            - pload[:, center + 1: center + 2]
        ) / denom
        supply = torch.sqrt(
            torch.clamp_min(left_loading * right_loading, 1e-8)
        )
        local_velocity = (
            pvelocity[:, center + distances + 1]
            - pvelocity[:, center - distances]
        ) / (2.0 * denom)
        score = (
            torch.log1p(supply)
            - _positive(self.barrier_scale) * barrier_cost
            - _positive(self.distance_scale)
            * denom
            / torch.clamp_min(local_velocity, 1e-3)
        )
        weights = torch.softmax(self.distance_logits[:distance_n], dim=0)
        return (score * weights.unsqueeze(0)).sum(dim=1)

    def forward(
        self,
        coarse: torch.Tensor,
        sequence: torch.Tensor,
        m0_feats: torch.Tensor,
        *,
        return_aux: bool = False,
    ):
        target = self._state(coarse, sequence, "target")
        target_is = self._operator(target)
        if self.consensus_differential:
            consensus = self._state(coarse, sequence, "consensus")
            consensus_is = self._operator(consensus)
            delta = _positive(self.delta_scale) * (target_is - consensus_is)
        else:
            consensus = None
            consensus_is = None
            delta = _positive(self.delta_scale) * target_is
        prediction = m0_feats[:, 0] + delta
        if return_aux:
            return prediction, delta, {
                "target": target,
                "consensus": consensus,
                "target_operator": target_is,
                "consensus_operator": consensus_is,
                "distance_weights": torch.softmax(self.distance_logits, dim=0),
            }
        return prediction

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
