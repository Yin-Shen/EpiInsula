#!/usr/bin/env python3
"""Regenerate one Direct run's test predictions from checkpoint and frozen data."""
from __future__ import annotations

import os

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.deepis_direct.data import (
    DataConfig,
    build_datasets,
    input_scaling_from_record,
    input_source_from_record,
)
from src.deepis_direct.model import DilatedISRegressor, ModelConfig
from src.deepis_direct.train import evaluate_split


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.astype(np.float64), b.astype(np.float64))[0, 1])


def verify(run_dir: Path, tolerance: float) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    dc = summary["data_config"]
    cells = tuple(dc.get("cells", summary.get("cells", [])))
    if not cells:
        raise ValueError(f"cannot reconstruct cells from {run_dir}")
    config = DataConfig(
        cells=cells,
        input_clip=float(dc.get("input_clip", 30.0)),
        use_arcsinh=bool(dc.get("use_arcsinh", True)),
        epi_channels=tuple(dc.get("epi_channels", range(6))),
        variant=dc.get("variant", "unified"),
        input_scaling=input_scaling_from_record(dc),
        input_source=input_source_from_record(dc),
        input_scaler_max_values_per_channel=int(
            dc.get("input_scaler_max_values_per_channel", 2_000_000)
        ),
        val_chroms=tuple(dc["val_chroms"]) if dc.get("val_chroms") is not None else None,
        test_chroms=tuple(dc["test_chroms"]) if dc.get("test_chroms") is not None else None,
    )
    bundle = build_datasets(config)
    coarse_half_kb = int(dc.get("coarse_half_kb", 250))
    keep = coarse_half_kb * 2
    if keep < bundle.test.x.shape[-1]:
        start = (bundle.test.x.shape[-1] - keep) // 2
        bundle.test.x = bundle.test.x[:, :, start : start + keep]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model = DilatedISRegressor(ModelConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    batch_size = int(summary.get("train_config", {}).get("batch_size", 512))
    result = evaluate_split(model, bundle.test, bundle, device, batch_size=batch_size)
    regenerated = result.pop("pred")
    with np.load(run_dir / "test_predictions.npz") as saved:
        saved_pred = saved["pred_std"].astype(np.float64)
        saved_chrom = saved["chrom"].copy()
        saved_pos = saved["pos"].copy()
        saved_cell = saved["cell"].copy()
        array_checks = {
            "y_std_equal": bool(np.array_equal(saved["y_std"], bundle.test.y_std)),
            "y_raw_equal": bool(np.array_equal(saved["y_raw"], bundle.test.y_raw)),
            "cell_equal": bool(np.array_equal(saved["cell"], bundle.test.cell)),
            "chrom_equal": bool(np.array_equal(saved["chrom"], bundle.test.chrom)),
            "pos_equal": bool(np.array_equal(saved["pos"], bundle.test.pos)),
        }
    difference = np.abs(regenerated - saved_pred)
    worst = int(np.argmax(difference))
    input_record = (
        bundle.input_standardizer.as_dict()
        if bundle.input_standardizer is not None else None
    )
    summary_scaler = summary.get("input_standardizer")
    checkpoint_scaler = checkpoint.get("input_standardizer")
    scaler_digest_equal = (
        (input_record is None and summary_scaler is None and checkpoint_scaler is None)
        or (
            input_record is not None
            and summary_scaler is not None
            and checkpoint_scaler is not None
            and input_record["sha256"] == summary_scaler["sha256"]
            == checkpoint_scaler["sha256"]
        )
    )
    report = {
        "run_dir": str(run_dir.resolve()),
        "device": str(device),
        "batch_size": batch_size,
        "n_test": int(len(regenerated)),
        "strict_checkpoint_load": True,
        "array_checks": array_checks,
        "input_scaler_digest_equal": bool(scaler_digest_equal),
        "prediction_max_abs_error": float(difference.max()),
        "prediction_mean_abs_error": float(difference.mean()),
        "prediction_abs_error_percentiles": {
            str(percentile): float(value)
            for percentile, value in zip(
                (50, 90, 99, 99.9, 100),
                np.percentile(difference, (50, 90, 99, 99.9, 100)),
            )
        },
        "predictions_exceeding_tolerance": int((difference > tolerance).sum()),
        "worst_prediction": {
            "index": worst,
            "cell": int(saved_cell[worst]),
            "chrom": int(saved_chrom[worst]),
            "pos": int(saved_pos[worst]),
            "saved": float(saved_pred[worst]),
            "regenerated": float(regenerated[worst]),
            "abs_error": float(difference[worst]),
        },
        "prediction_pearson": pearson(regenerated, saved_pred),
        "tolerance": tolerance,
        "metrics_regenerated": result,
    }
    report["pass"] = bool(
        all(array_checks.values())
        and scaler_digest_equal
        and report["prediction_max_abs_error"] <= tolerance
    )
    (run_dir / "reproduction_check.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    report = verify(run_dir, args.tolerance)
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
