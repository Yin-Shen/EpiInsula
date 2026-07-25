#!/usr/bin/env python3
"""Rebuild one clean shallow-baseline prediction set from saved models/data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from scripts.deepis_direct.baselines_at_window import (
    ROOT,
    _feature_names,
    _featurize_pretransformed,
    _file_sha256,
)
from src.deepis_direct.data import DataConfig, build_datasets


def _relative_or_absolute(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def verify(summary_path: Path, tolerance: float) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cell = summary["cell"]
    dc = summary["data_config"]
    config = DataConfig(
        cells=(cell,),
        variant=dc["variant"],
        val_chroms=tuple(dc["val_chroms"]) if dc.get("val_chroms") is not None else None,
        test_chroms=tuple(dc["test_chroms"]) if dc.get("test_chroms") is not None else None,
        input_scaling=dc["input_scaling"],
        input_source=dc["input_source"],
        input_scaler_max_values_per_channel=int(dc["input_scaler_max_values_per_channel"]),
    )
    if config.input_scaling != "train_robust" or config.input_source != "h5_float32":
        raise ValueError("formal baseline reproduction requires train_robust+h5_float32")

    artifacts = summary["artifacts"]
    prediction_path = _relative_or_absolute(artifacts["predictions"])
    ridge_path = _relative_or_absolute(artifacts["ridge_models"])
    xgboost_path = _relative_or_absolute(artifacts["xgboost_model"])
    errors: list[str] = []
    for label, path, hash_key in (
        ("predictions", prediction_path, "predictions_sha256"),
        ("ridge_models", ridge_path, "ridge_models_sha256"),
        ("xgboost_model", xgboost_path, "xgboost_model_sha256"),
    ):
        if not path.exists():
            errors.append(f"missing {label}: {path}")
        elif _file_sha256(path) != artifacts.get(hash_key):
            errors.append(f"artifact hash mismatch: {label}")
    if errors:
        return {"summary": str(summary_path), "pass": False, "errors": errors}

    provenance = summary["run_provenance"]
    for relative, expected in provenance["source_sha256"].items():
        path = ROOT / relative
        if not path.exists() or _file_sha256(path) != expected:
            errors.append(f"run source mismatch: {relative}")

    bundle = build_datasets(config)
    reconstructed_scaler = (
        bundle.input_standardizer.as_dict()
        if bundle.input_standardizer is not None else None
    )
    recorded_scaler = summary.get("input_standardizer")
    if not reconstructed_scaler or not recorded_scaler:
        errors.append("missing reconstructed/recorded input scaler")
    elif reconstructed_scaler["sha256"] != recorded_scaler.get("sha256"):
        errors.append("input scaler digest mismatch")

    Xtr = _featurize_pretransformed(bundle.train.x)
    Xva = _featurize_pretransformed(bundle.val.x)
    Xte = _featurize_pretransformed(bundle.test.x)
    with np.load(ridge_path) as models:
        model_arrays = {key: models[key].copy() for key in models.files}
    expected_names = np.asarray(_feature_names())
    if not np.array_equal(model_arrays["feature_names"], expected_names):
        errors.append("feature-name identity mismatch")
    mean = model_arrays["feature_mean"].astype(np.float32)
    std = model_arrays["feature_std"].astype(np.float32)
    observed_mean = Xtr.mean(axis=0)
    observed_std = Xtr.std(axis=0) + 1e-8
    feature_mean_error = _max_abs(mean, observed_mean)
    feature_std_error = _max_abs(std, observed_std)
    if feature_mean_error != 0.0 or feature_std_error != 0.0:
        errors.append("feature standardizer does not reproduce exactly")
    Xva = (Xva - mean) / std
    Xte = (Xte - mean) / std

    with np.load(prediction_path) as archive:
        saved = {key: archive[key].copy() for key in archive.files}
    array_checks = {
        "test_y_equal": np.array_equal(saved["y"], bundle.test.y_raw),
        "test_chrom_equal": np.array_equal(saved["chrom"], bundle.test.chrom),
        "test_pos_equal": np.array_equal(saved["pos"], bundle.test.pos),
        "val_y_equal": np.array_equal(saved["y_val"], bundle.val.y_raw),
        "val_chrom_equal": np.array_equal(saved["chrom_val"], bundle.val.chrom),
        "val_pos_equal": np.array_equal(saved["pos_val"], bundle.val.pos),
    }
    if not all(array_checks.values()):
        errors.append("saved validation/test arrays do not match reconstructed data")

    prediction_errors: dict[str, dict[str, float]] = {}
    for prefix, saved_key, saved_val_key in (
        ("b1", "b1_ridge_ctcf_pred", "b1_ridge_ctcf_pred_val"),
        ("b2", "b2_ridge_all_pred", "b2_ridge_all_pred_val"),
    ):
        columns = model_arrays[f"{prefix}_columns"].astype(np.int64)
        coef = model_arrays[f"{prefix}_coef"].astype(np.float64)
        intercept = float(model_arrays[f"{prefix}_intercept"])
        test_pred = Xte[:, columns].astype(np.float64) @ coef + intercept
        val_pred = Xva[:, columns].astype(np.float64) @ coef + intercept
        test_error = _max_abs(test_pred, saved[saved_key])
        val_error = _max_abs(val_pred, saved[saved_val_key])
        prediction_errors[prefix] = {"test_max_abs_error": test_error,
                                     "val_max_abs_error": val_error}
        if max(test_error, val_error) > tolerance:
            errors.append(f"{prefix} prediction replay exceeds tolerance")

    booster = xgb.Booster()
    booster.load_model(str(xgboost_path))
    iteration_range = tuple(
        int(value)
        for value in summary["baselines"]["B3_xgboost"]["prediction_iteration_range"]
    )
    xgb_test = booster.predict(xgb.DMatrix(Xte), iteration_range=iteration_range)
    xgb_val = booster.predict(xgb.DMatrix(Xva), iteration_range=iteration_range)
    xgb_test_error = _max_abs(xgb_test, saved["b3_xgboost_pred"])
    xgb_val_error = _max_abs(xgb_val, saved["b3_xgboost_pred_val"])
    prediction_errors["b3"] = {"test_max_abs_error": xgb_test_error,
                               "val_max_abs_error": xgb_val_error}
    if max(xgb_test_error, xgb_val_error) > tolerance:
        errors.append("b3 prediction replay exceeds tolerance")

    report = {
        "summary": str(summary_path.resolve()),
        "cell": cell,
        "tolerance": tolerance,
        "array_checks": array_checks,
        "input_scaler_digest_equal": (
            bool(reconstructed_scaler and recorded_scaler)
            and reconstructed_scaler["sha256"] == recorded_scaler["sha256"]
        ),
        "feature_mean_max_abs_error": feature_mean_error,
        "feature_std_max_abs_error": feature_std_error,
        "prediction_errors": prediction_errors,
        "errors": errors,
        "pass": not errors,
    }
    output = summary_path.with_name(f"{cell}_reproduction_check.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["output"] = str(output.resolve())
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    summary = args.summary if args.summary.is_absolute() else ROOT / args.summary
    report = verify(summary, args.tolerance)
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
