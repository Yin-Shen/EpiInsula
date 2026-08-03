"""Restricted loading for EpiInsula-generated PyTorch checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.torch_version import TorchVersion


def load_checkpoint(path: str | Path, *, map_location: Any = "cpu") -> dict:
    """Load tensor/basic-type checkpoints without unrestricted pickle execution."""
    with torch.serialization.safe_globals([TorchVersion]):
        payload = torch.load(
            path,
            map_location=map_location,
            weights_only=True,
        )
    if not isinstance(payload, dict):
        raise ValueError(f"checkpoint must contain a mapping: {path}")
    return payload
