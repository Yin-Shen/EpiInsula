from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyBigWig

from src.utils.config import project_root, resolve_path


@dataclass(frozen=True)
class CellLineSpec:
    name: str
    signals: dict[str, Path]
    target: Path


def load_cell_specs(cfg: dict[str, Any]) -> list[CellLineSpec]:
    root = project_root()
    specs = []
    for name, item in cfg["cell_lines"].items():
        signals = {sig: resolve_path(path, root) for sig, path in item["signals"].items()}
        target = resolve_path(item["target"], root)
        specs.append(CellLineSpec(name=name, signals=signals, target=target))
    return specs


def open_bigwig(path: Path):
    bw = pyBigWig.open(str(path))
    if bw is None:
        raise OSError(f"failed to open bigWig: {path}")
    return bw


def fetch_values(bw, chrom: str, start: int, end: int) -> np.ndarray:
    values = bw.values(chrom, start, end, numpy=True)
    return np.asarray(values, dtype=np.float32)


def clean_values(values: np.ndarray) -> np.ndarray:
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def fixed_window(values: np.ndarray, expected_bp: int) -> np.ndarray:
    if len(values) != expected_bp:
        raise ValueError(f"window length mismatch: expected {expected_bp}, got {len(values)}")
    cleaned = clean_values(values)
    if not np.isfinite(cleaned).all():
        raise ValueError("non-finite values remain after cleaning")
    return cleaned


def bin_mean(values: np.ndarray, step: int) -> np.ndarray:
    if len(values) % step != 0:
        raise ValueError(f"cannot reshape {len(values)} values by step {step}")
    return values.reshape(len(values) // step, step).mean(axis=1).astype(np.float32)


def extract_dual_scale_sample(
    spec: CellLineSpec,
    chrom: str,
    center: int,
    fine_half_window: int,
    fine_step: int,
    coarse_half_window: int,
    coarse_step: int,
    signal_order: list[str],
) -> tuple[np.ndarray, np.ndarray, float]:
    fine_rows = []
    coarse_rows = []
    opened = []
    try:
        for signal in signal_order:
            bw = open_bigwig(spec.signals[signal])
            opened.append(bw)
            fine_raw = fetch_values(bw, chrom, center - fine_half_window, center + fine_half_window)
            coarse_raw = fetch_values(bw, chrom, center - coarse_half_window, center + coarse_half_window)
            fine_rows.append(bin_mean(fixed_window(fine_raw, fine_half_window * 2), fine_step))
            coarse_rows.append(bin_mean(fixed_window(coarse_raw, coarse_half_window * 2), coarse_step))
        target_bw = open_bigwig(spec.target)
        opened.append(target_bw)
        target_raw = fetch_values(target_bw, chrom, center - 5000, center + 5000)
        finite = np.isfinite(target_raw)
        if not finite.any():
            raise ValueError(f"target has no finite values at {spec.name} {chrom}:{center}")
        target = float(np.nanmean(target_raw[finite]))
    finally:
        for bw in opened:
            bw.close()
    fine = np.stack(fine_rows).astype(np.float32)
    coarse = np.stack(coarse_rows).astype(np.float32)
    if not np.isfinite(fine).all() or not np.isfinite(coarse).all() or not np.isfinite(target):
        raise ValueError(f"non-finite extracted sample at {spec.name} {chrom}:{center}")
    return fine, coarse, target
