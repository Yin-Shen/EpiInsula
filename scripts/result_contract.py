"""Validation helpers for resumable comparison-run artifacts."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from epiinsula.backbones import BACKBONES
from epiinsula.checkpoint import load_checkpoint


PREDICTION_KEYS = {"pred_std", "y_std", "y_raw", "cell", "chrom", "pos"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(payload, dict), f"{path.name} must contain a JSON object")
    return payload


def _expected_test_rows(
    root: Path, cell: str, test_chroms: tuple[int, ...]
) -> dict[str, np.ndarray]:
    h5_path = root / f"data/processed/joint_v8_{cell}_win1m.h5"
    _require(h5_path.is_file(), f"missing frozen input: {h5_path.relative_to(root)}")
    with h5py.File(h5_path, "r") as handle:
        required = {"valid_mask", "chrom_id", "sample_pos", "y"}
        _require(required <= set(handle), f"incomplete input HDF5: {h5_path.name}")
        valid = np.asarray(handle["valid_mask"][:], dtype=bool)
        chrom = np.asarray(handle["chrom_id"][:], dtype=np.int16)
        rows = valid & np.isin(chrom, np.asarray(test_chroms, dtype=np.int16))
        return {
            "chrom": chrom[rows],
            "pos": np.asarray(handle["sample_pos"][:], dtype=np.int64)[rows],
            "y_raw": np.asarray(handle["y"][:], dtype=np.float32)[rows],
        }


def validate_prediction_file(
    path: Path,
    *,
    root: Path,
    cell: str,
    test_chroms: tuple[int, ...],
    y_mean: float,
    y_scale: float,
) -> dict[str, np.ndarray]:
    """Validate prediction identity against the exact held-out HDF5 rows."""
    _require(path.is_file(), f"missing {path.name}")
    _require(math.isfinite(y_mean), "non-finite target mean")
    _require(math.isfinite(y_scale) and y_scale > 0, "invalid target scale")
    expected = _expected_test_rows(root, cell, test_chroms)
    with np.load(path, allow_pickle=False) as archive:
        _require(set(archive.files) == PREDICTION_KEYS, "prediction member set mismatch")
        arrays = {key: np.asarray(archive[key]) for key in PREDICTION_KEYS}
    n_expected = len(expected["y_raw"])
    for key, value in arrays.items():
        _require(value.ndim == 1, f"{key} must be one-dimensional")
        _require(len(value) == n_expected, f"{key} length mismatch")
    for key in ("pred_std", "y_std", "y_raw"):
        _require(np.issubdtype(arrays[key].dtype, np.number), f"{key} must be numeric")
        _require(np.isfinite(arrays[key]).all(), f"{key} contains non-finite values")
    _require(np.array_equal(arrays["chrom"], expected["chrom"]), "chromosome identity mismatch")
    _require(np.array_equal(arrays["pos"], expected["pos"]), "position identity mismatch")
    _require(np.array_equal(arrays["y_raw"], expected["y_raw"]), "raw target identity mismatch")
    _require(np.all(arrays["cell"] == 0), "single-cell output must use cell index 0")
    expected_y_std = (expected["y_raw"].astype(np.float64) - y_mean) / y_scale
    _require(
        np.allclose(arrays["y_std"], expected_y_std, rtol=1e-6, atol=1e-6),
        "standardized target mismatch",
    )
    return arrays


def _valid_freeze_digest(value: Any, expected: str | None) -> bool:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        return False
    return expected is None or value == expected


def validate_learned_run(
    out_dir: Path,
    *,
    root: Path,
    backbone: str,
    fold: int,
    cell: str,
    seed: int,
    split: dict[str, tuple[int, ...]],
    protocol: dict[str, Any],
    freeze_digest: str | None,
) -> tuple[bool, str]:
    """Return whether a learned comparison directory is safe to resume past."""
    try:
        for name in ("best.pt", "summary.json", "history.json", "test_predictions.npz"):
            _require((out_dir / name).is_file(), f"missing {name}")
        summary = _load_json(out_dir / "summary.json")
        _require(summary.get("backbone") == backbone, "backbone mismatch")
        _require(summary.get("loss") == protocol["loss"], "loss mismatch")
        _require(summary.get("cells") == [cell], "cell mismatch")
        data = summary.get("data_config", {})
        _require(data.get("variant") == protocol["variant"], "variant mismatch")
        _require(data.get("coarse_half_kb") == protocol["coarse_half_kb"], "window mismatch")
        _require(data.get("input_scaling") == protocol["input_scaling"], "scaling mismatch")
        _require(data.get("input_source") == protocol["input_source"], "input-source mismatch")
        _require(data.get("epi_channels") == list(range(6)), "channel mismatch")
        _require(data.get("val_chroms") == list(split["val"]), "validation split mismatch")
        _require(data.get("test_chroms") == list(split["test"]), "test split mismatch")
        train = summary.get("train_config", {})
        for key in ("lr", "weight_decay", "pearson_weight", "batch_size", "max_epochs", "patience"):
            _require(train.get(key) == protocol[key], f"training field mismatch: {key}")
        _require(train.get("seed") == seed, "seed mismatch")
        _require(train.get("coarse_half_kb") == protocol["coarse_half_kb"], "training window mismatch")
        _require(train.get("train_frac") == 1.0, "training fraction mismatch")
        expected_train_defaults = {
            "warmup_epochs": 2,
            "huber_beta": 1.0,
            "grad_clip": 1.0,
            "reverse_aug": True,
            "amp": True,
            "out_dir": "results",
            "tag": f"CMP_{backbone}_F{fold}_{cell}",
            "init_from": None,
        }
        for key, value in expected_train_defaults.items():
            _require(train.get(key) == value, f"training field mismatch: {key}")
        provenance = summary.get("run_provenance", {})
        _require(
            _valid_freeze_digest(provenance.get("freeze_manifest_sha256"), freeze_digest),
            "freeze-manifest binding mismatch",
        )
        standardizer = summary.get("y_standardizer", {})
        y_mean = float(standardizer["mean"][cell])
        y_scale = float(standardizer["std"][cell])
        arrays = validate_prediction_file(
            out_dir / "test_predictions.npz", root=root, cell=cell,
            test_chroms=tuple(split["test"]), y_mean=y_mean, y_scale=y_scale,
        )
        observed = float(np.corrcoef(
            arrays["pred_std"].astype(np.float64), arrays["y_std"].astype(np.float64)
        )[0, 1])
        recorded = float(summary["test"]["per_cell_pearson"][cell])
        _require(math.isclose(observed, recorded, rel_tol=1e-8, abs_tol=1e-8), "metric mismatch")
        checkpoint = load_checkpoint(out_dir / "best.pt", map_location="cpu")
        _require(checkpoint.get("backbone") == backbone, "checkpoint backbone mismatch")
        _require(checkpoint.get("model_config") == summary.get("model_config"), "checkpoint model config mismatch")
        base_config = BACKBONES[backbone][1]()
        expected_model_config = {
            **base_config.__dict__,
            "n_tracks": 6,
            "dropout": 0.3,
        }
        _require(
            summary.get("model_config") == expected_model_config,
            "model configuration differs from the registered comparison recipe",
        )
        _require(checkpoint.get("y_standardizer") == standardizer, "checkpoint target scaler mismatch")
        _require(checkpoint.get("run_provenance") == provenance, "checkpoint provenance mismatch")
        _require(checkpoint.get("train_config") == train, "checkpoint training config mismatch")
        _require(
            checkpoint.get("input_standardizer") == summary.get("input_standardizer"),
            "checkpoint input scaler mismatch",
        )
        checkpoint_data = checkpoint.get("data_config", {})
        expected_checkpoint_data = {
            "cells": (cell,),
            "input_clip": 30.0,
            "use_arcsinh": True,
            "epi_channels": tuple(range(6)),
            "variant": protocol["variant"],
            "input_scaling": protocol["input_scaling"],
            "input_source": protocol["input_source"],
            "input_scaler_max_values_per_channel": 2_000_000,
            "val_chroms": tuple(split["val"]),
            "test_chroms": tuple(split["test"]),
        }
        _require(checkpoint_data == expected_checkpoint_data, "checkpoint data config mismatch")
        model_class, config_class = BACKBONES[backbone]
        model = model_class(config_class(**checkpoint["model_config"]))
        model.load_state_dict(checkpoint["model_state"], strict=True)
        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        _require(summary.get("n_parameters") == n_parameters, "parameter-count mismatch")
        history = json.loads((out_dir / "history.json").read_text(encoding="utf-8"))
        _require(isinstance(history, list) and history, "empty training history")
        _require(0 <= int(summary["best_epoch"]) < len(history), "best epoch mismatch")
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, json.JSONDecodeError) as exc:
        return False, str(exc)
    return True, "validated"


def validate_tabular_run(
    out_dir: Path,
    *,
    root: Path,
    method: str,
    fold: int,
    cell: str,
    seed: int,
    split: dict[str, tuple[int, ...]],
    freeze_digest: str | None,
) -> tuple[bool, str]:
    """Validate a task-adapted tree/linear comparison output."""
    try:
        summary = _load_json(out_dir / "summary.json")
        _require(summary.get("method") == method, "method mismatch")
        _require(summary.get("cells") == [cell], "cell mismatch")
        _require(summary.get("fold") == fold, "fold mismatch")
        _require(summary.get("seed") == seed, "seed mismatch")
        data = summary.get("data_config", {})
        _require(data.get("variant") == "win1m", "variant mismatch")
        _require(data.get("coarse_half_kb") == 700, "window mismatch")
        _require(data.get("input_scaling") == "train_robust", "scaling mismatch")
        _require(data.get("input_source") == "h5_float32", "input-source mismatch")
        _require(data.get("epi_channels") == list(range(6)), "channel mismatch")
        _require(data.get("val_chroms") == list(split["val"]), "validation split mismatch")
        _require(data.get("test_chroms") == list(split["test"]), "test split mismatch")
        provenance = summary.get("run_provenance", {})
        _require(
            _valid_freeze_digest(provenance.get("freeze_manifest_sha256"), freeze_digest),
            "freeze-manifest binding mismatch",
        )
        standardizer = summary.get("y_standardizer", {})
        arrays = validate_prediction_file(
            out_dir / "test_predictions.npz", root=root, cell=cell,
            test_chroms=tuple(split["test"]),
            y_mean=float(standardizer["mean"][cell]),
            y_scale=float(standardizer["std"][cell]),
        )
        observed = float(np.corrcoef(
            arrays["pred_std"].astype(np.float64), arrays["y_std"].astype(np.float64)
        )[0, 1])
        recorded = float(summary["test"]["per_cell_pearson"][cell])
        _require(math.isclose(observed, recorded, rel_tol=1e-6, abs_tol=1e-6), "metric mismatch")
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, json.JSONDecodeError) as exc:
        return False, str(exc)
    return True, "validated"
