"""Canonical input/target conventions.

* TARGET: all models predict RAW insulation score (IS). No target transform, no
  z-scoring of y. The deviation metric subtracts M0 at evaluation time only.
* INPUT: robust-scaled epigenomic/sequence tracks are clamped to +/-INPUT_CLIP at
  train and eval time (matches the existing pipeline clip=5.0).
"""
from __future__ import annotations

import numpy as np

INPUT_CLIP = 5.0
TARGET_TRANSFORM = "none"  # raw IS, no transform


def clip_inputs(x, clip: float = INPUT_CLIP):
    return np.clip(np.asarray(x, np.float32), -clip, clip)


def describe() -> dict:
    return {
        "target": "raw insulation score (IS), no transform",
        "input_clip": INPUT_CLIP,
        "deviation_space": "raw IS minus canonical M0, computed at eval time",
    }
