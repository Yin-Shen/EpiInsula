"""Run-level boundary diagnostic for EpiInsula (per-cell, no transfer).

Insulation boundaries are local minima of the insulation-score track. We call
boundaries on the true and the predicted IS track, match them within a genomic
tolerance, and report precision/recall/F1. The detection prominence is selected
on the validation chromosome or chromosomes recorded for the run and applied
once to its test chromosomes; the resulting boundary density is reported so the
threshold cannot silently inflate F1.

This diagnostic uses minima of the measured insulation profile as its reference.
It is distinct from the manuscript Figure 3B and Supplementary Table S4 analysis,
which compares pooled out-of-fold predictions with released 4DN boundary BED calls
and selects prominence retrospectively on the same pooled held-out series. The
manuscript therefore reports that separate quantity as a descriptive upper bound.

Predictions are recomputed from the saved checkpoint, so this works for any run
regardless of which prediction arrays train.py stored.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import find_peaks

from epiinsula.checkpoint import load_checkpoint
from epiinsula.data import (
    DataConfig,
    fit_y_standardizer,
    input_scaling_from_record,
    input_source_from_record,
    load_cell_split,
)
from epiinsula.model import DilatedISRegressor, ModelConfig

BIN_BP = 10_000


def _load_model(run_dir: Path, device: torch.device) -> DilatedISRegressor:
    ckpt = load_checkpoint(run_dir / "best.pt", map_location=device)
    model = DilatedISRegressor(ModelConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def _crop_center(x: np.ndarray, coarse_half_kb: int) -> np.ndarray:
    """Reproduce train.py's center-crop of the coarse window to +/-coarse_half_kb
    (1 kb bins). Without this, a checkpoint trained on a cropped window (e.g. the
    locked +/-700kb / win1m runs, cropped from a +/-1000kb / 2000-bin array down
    to 1400 bins) would be evaluated on the full un-cropped array instead -- an
    out-of-distribution window/shape the model never trained on.
    """
    full_bins = x.shape[-1]
    keep = coarse_half_kb * 2
    if keep < full_bins:
        start = (full_bins - keep) // 2
        return x[:, :, start : start + keep]
    return x


@torch.inference_mode()
def _predict(model, cell, split, config, standardizer, device, coarse_half_kb: int) -> dict:
    part = load_cell_split(cell, split, config)
    x = _crop_center(part["x"], coarse_half_kb)
    pred = np.empty(x.shape[0], dtype=np.float64)
    for s in range(0, x.shape[0], 512):
        xb = torch.from_numpy(x[s : s + 512]).to(device)
        pred[s : s + 512] = model(xb).float().cpu().numpy()
    pred_raw = pred * standardizer.std[cell] + standardizer.mean[cell]
    return {"pred": pred_raw, "y": part["y"].astype(np.float64), "chrom": part["chrom"], "pos": part["pos"]}


def call_boundaries(values: np.ndarray, positions: np.ndarray, prominence: float) -> np.ndarray:
    """Local minima of `values` (= peaks of -values) within contiguous 10 kb runs."""
    order = np.argsort(positions)
    v = values[order]
    p = positions[order]
    boundaries: list[int] = []
    seg_start = 0
    n = len(p)
    for i in range(1, n + 1):
        if i == n or p[i] - p[i - 1] != BIN_BP:
            seg = v[seg_start:i]
            if len(seg) >= 3:
                peaks, _ = find_peaks(-seg, prominence=prominence)
                boundaries.extend(p[seg_start:i][peaks].tolist())
            seg_start = i
    return np.array(sorted(boundaries), dtype=np.int64)


def _match(pred_b: np.ndarray, true_b: np.ndarray, tol_bp: int) -> tuple[int, int, int, list[int]]:
    used: set[int] = set()
    tp = 0
    offsets: list[int] = []
    for t in true_b:
        best_j, best_d = -1, tol_bp + 1
        for j, pb in enumerate(pred_b):
            if j in used:
                continue
            d = abs(int(pb) - int(t))
            if d <= tol_bp and d < best_d:
                best_d, best_j = d, j
        if best_j >= 0:
            used.add(best_j)
            tp += 1
            offsets.append(best_d)
    fp = len(pred_b) - len(used)
    fn = len(true_b) - tp
    return tp, fp, fn, offsets


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def _f1_over_chroms(data: dict, prominence: float, tol_bp: int) -> tuple[float, float, float, int, int]:
    tp = fp = fn = 0
    n_true = n_pred = 0
    for c in np.unique(data["chrom"]):
        m = data["chrom"] == c
        true_b = call_boundaries(data["y"][m], data["pos"][m], prominence)
        pred_b = call_boundaries(data["pred"][m], data["pos"][m], prominence)
        n_true += len(true_b)
        n_pred += len(pred_b)
        a, b, d, _ = _match(pred_b, true_b, tol_bp)
        tp += a
        fp += b
        fn += d
    return (*_prf(tp, fp, fn), n_true, n_pred)


def evaluate_boundaries(run_dir: Path) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text())
    cell = summary["data_config"]["cells"][0]
    # Reconstruct the exact window and HDF5 variant recorded by the training run.
    variant = summary["data_config"].get("variant", "unified")
    coarse_half_kb = int(summary["data_config"].get("coarse_half_kb", 250))
    # Reconstruct the exact chromosome split as well; partial split metadata is
    # invalid because it cannot identify the held-out evaluation partition.
    val_chroms = summary["data_config"].get("val_chroms")
    test_chroms = summary["data_config"].get("test_chroms")
    if (val_chroms is None) != (test_chroms is None):
        raise ValueError(f"{run_dir}: val_chroms/test_chroms must both be set or both absent")
    config = DataConfig(
        cells=(cell,),
        variant=variant,
        input_scaling=input_scaling_from_record(summary["data_config"]),
        input_source=input_source_from_record(summary["data_config"]),
        val_chroms=tuple(val_chroms) if val_chroms is not None else None,
        test_chroms=tuple(test_chroms) if test_chroms is not None else None,
    )
    standardizer = fit_y_standardizer(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(run_dir, device)
    val = _predict(model, cell, "val", config, standardizer, device, coarse_half_kb)
    test = _predict(model, cell, "test", config, standardizer, device, coarse_half_kb)

    # Select detection prominence on validation (tolerance +/-1 bin).
    grid = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
    best_p, best_f1 = grid[0], -1.0
    for prom in grid:
        _, _, f1, _, _ = _f1_over_chroms(val, prom, BIN_BP)
        if f1 > best_f1:
            best_f1, best_p = f1, prom

    out = {
        "cell": cell,
        "estimand": "validation-selected, test-scored run-level diagnostic",
        "reference_boundaries": "local minima of the measured insulation profile",
        "selected_prominence": best_p,
        "val_f1": best_f1,
        "test": {},
    }
    for tol_bins in (1, 2):
        prec, rec, f1, n_true, n_pred = _f1_over_chroms(test, best_p, tol_bins * BIN_BP)
        out["test"][f"tol_{tol_bins * 10}kb"] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "n_true_boundaries": n_true,
            "n_pred_boundaries": n_pred,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    report = evaluate_boundaries(args.run_dir)
    (args.run_dir / "boundary_f1.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
