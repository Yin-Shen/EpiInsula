"""Cohesin-Occupancy Insulation (COI) model package.

An interpretable, low-capacity mechanistic readout for cell-specific insulation-score
deviation. The headline mechanism is a differentiable physical insulation potential
built from the cohesin-occupancy landscape (RAD21), modulated multiplicatively by
chromatin accessibility (ATAC). No opaque encoder. See src/coi/model.py.
"""
from __future__ import annotations

from src.coi.model import CohesinOccupancyInsulation, coi_barrier_readout

__all__ = ["CohesinOccupancyInsulation", "coi_barrier_readout"]
