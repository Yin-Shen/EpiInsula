"""Per-cell evaluation for EpiInsula.

Strictly within-cell: metrics are computed for each cell on its own held-out
chromosomes. There is no cross-cell transfer evaluation of any kind.

Consumes the artifacts written by ``train.py``:
  summary.json          (holds the per-cell y-standardizer and config)
  test_predictions.npz  (pred_std, y_std, y_raw, cell, chrom, pos)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path("/home/coder/DeepIS_v8")

# chrom_id -> name (chr1..chr22 = 0..21, chrX = 22), per the build's chrom_map.
CHROM_NAME = {i: f"chr{i + 1}" for i in range(22)} | {22: "chrX"}


def _corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan"), float("nan")
    return float(pearsonr(a, b)[0]), float(spearmanr(a, b)[0])


def _regression_block(pred_raw: np.ndarray, y_raw: np.ndarray) -> dict:
    pearson, spearman = _corr(pred_raw, y_raw)
    err = pred_raw.astype(np.float64) - y_raw.astype(np.float64)
    return {
        "n": int(pred_raw.size),
        "pearson": pearson,
        "spearman": spearman,
        "mse": float(np.mean(err**2)),
        "mae": float(np.mean(np.abs(err))),
    }


def evaluate_run(run_dir: Path) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text())
    pred = np.load(run_dir / "test_predictions.npz")
    cells = summary["data_config"]["cells"]
    mean = summary["y_standardizer"]["mean"]
    std = summary["y_standardizer"]["std"]

    pred_std = pred["pred_std"]
    y_raw = pred["y_raw"]
    cell_idx = pred["cell"]
    chrom = pred["chrom"]

    results: dict[str, dict] = {}
    for ci, cell in enumerate(cells):
        cmask = cell_idx == ci
        if cmask.sum() == 0:
            continue
        pred_raw = pred_std[cmask] * std[cell] + mean[cell]
        cell_block = {"overall": _regression_block(pred_raw, y_raw[cmask])}
        per_chrom = {}
        for chrom_id in np.unique(chrom[cmask]):
            sub = chrom[cmask] == chrom_id
            per_chrom[CHROM_NAME.get(int(chrom_id), str(int(chrom_id)))] = (
                _regression_block(pred_raw[sub], y_raw[cmask][sub])
            )
        cell_block["per_chrom"] = per_chrom
        results[cell] = cell_block
    return {"run_dir": str(run_dir), "cells": cells, "metrics": results}


def _format(report: dict) -> str:
    lines = []
    for cell, block in report["metrics"].items():
        o = block["overall"]
        lines.append(
            f"{cell:9s} overall  n={o['n']:6d}  Pearson={o['pearson']:.4f}  "
            f"Spearman={o['spearman']:.4f}  MSE={o['mse']:.4f}  MAE={o['mae']:.4f}"
        )
        for chrom_name, m in block["per_chrom"].items():
            lines.append(
                f"          {chrom_name:6s} n={m['n']:6d}  Pearson={m['pearson']:.4f}  "
                f"Spearman={m['spearman']:.4f}  MSE={m['mse']:.4f}"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="results/deepis_direct/<tag>_seed<n>")
    args = parser.parse_args()
    report = evaluate_run(args.run_dir)
    (args.run_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    print(_format(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
