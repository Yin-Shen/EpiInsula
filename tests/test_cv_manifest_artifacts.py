"""Synthetic contract tests for reference-CNN result acceptance."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch

from epiinsula.model import DilatedISRegressor, ModelConfig
from scripts import make_cv_manifest as manifest


CELL = "gm12878"
FOLD = 0
SEED = 42
SPLIT = manifest.FOLDS[FOLD]


def _write_predictions(path: Path, payload: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **payload)


def _make_valid_run(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(manifest, "ROOT", tmp_path)
    monkeypatch.delenv("EPIINSULA_FREEZE_SHA256", raising=False)
    manifest._frozen_h5_test_arrays.cache_clear()

    h5_path = tmp_path / f"data/processed/joint_v8_{CELL}_win1m.h5"
    h5_path.parent.mkdir(parents=True)
    # Two rows per held-out chromosome make a one-row truncation invisible to
    # the former unique-chromosome-set check while still violating completeness.
    chrom = np.asarray([0, 0, 1, 10, 10, 14, 14, 19, 19, 20, 20], dtype=np.int16)
    pos = np.asarray(
        [0, 10_000, 0, 20_000, 30_000, 40_000, 50_000,
         60_000, 70_000, 80_000, 90_000],
        dtype=np.int64,
    )
    y = np.linspace(-2.0, 3.0, chrom.size, dtype=np.float32)
    valid = np.ones(chrom.size, dtype=bool)
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("chrom_id", data=chrom)
        handle.create_dataset("sample_pos", data=pos)
        handle.create_dataset("y", data=y)
        handle.create_dataset("valid_mask", data=valid)

    test_mask = np.isin(chrom, SPLIT["test"])
    y_mean, y_std = 1.25, 2.5
    prediction_payload = {
        "pred_std": np.linspace(-0.5, 0.5, int(test_mask.sum()), dtype=np.float64),
        "y_std": ((y[test_mask] - y_mean) / y_std).astype(np.float32),
        "y_raw": y[test_mask].astype(np.float32),
        "cell": np.zeros(int(test_mask.sum()), dtype=np.int16),
        "chrom": chrom[test_mask].astype(np.int16),
        "pos": pos[test_mask].astype(np.int64),
    }
    test_pearson = float(np.corrcoef(
        prediction_payload["pred_std"].astype(np.float64),
        prediction_payload["y_std"].astype(np.float64),
    )[0, 1])

    model_config_json = manifest._expected_model_config()
    model_config_checkpoint = {
        **model_config_json,
        "dilations": tuple(model_config_json["dilations"]),
    }
    model = DilatedISRegressor(ModelConfig(**model_config_checkpoint))
    provenance = {
        "source_sha256": {"epiinsula/model.py": "synthetic"},
        "freeze_manifest_sha256": None,
    }
    input_standardizer = {"sha256": "synthetic-input-scaler"}
    y_standardizer = {
        "mean": {CELL: y_mean},
        "std": {CELL: y_std},
    }
    train_config = manifest._expected_train_config(FOLD, CELL, SEED)
    checkpoint = {
        "model_state": model.state_dict(),
        "model_config": model_config_checkpoint,
        "data_config": manifest._expected_checkpoint_data_config(CELL, SPLIT),
        "train_config": train_config,
        "y_standardizer": y_standardizer,
        "input_standardizer": input_standardizer,
        "run_provenance": provenance,
    }
    summary = {
        "cells": [CELL],
        "best_epoch": 0,
        "n_parameters": model.count_parameters(),
        "val_macro_pearson": 0.1,
        "test": {
            "macro_pearson": test_pearson,
            "pooled_pearson": test_pearson,
            "per_cell_pearson": {CELL: test_pearson},
        },
        "model_config": model_config_json,
        "data_config": manifest._expected_data_config(CELL, SPLIT),
        "train_config": train_config,
        "y_standardizer": y_standardizer,
        "input_standardizer": input_standardizer,
        "run_provenance": provenance,
    }

    run = tmp_path / f"results/OOF_F{FOLD}_{CELL}_seed{SEED}"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run / "history.json").write_text(json.dumps([{"epoch": 0}]), encoding="utf-8")
    torch.save(checkpoint, run / "best.pt")
    _write_predictions(run / "test_predictions.npz", prediction_payload)
    return run, checkpoint, prediction_payload


def _status(run: Path) -> str:
    return manifest.expected_status(
        run,
        SPLIT,
        fold=FOLD,
        cell=CELL,
        seed=SEED,
    )


def test_accepts_complete_h5_aligned_run(tmp_path, monkeypatch) -> None:
    run, _, _ = _make_valid_run(tmp_path, monkeypatch)
    assert _status(run) == "done"


def test_rejects_truncated_predictions_even_when_all_chromosomes_remain(
    tmp_path, monkeypatch
) -> None:
    run, _, payload = _make_valid_run(tmp_path, monkeypatch)
    truncated = {name: values[:-1] for name, values in payload.items()}
    assert set(np.unique(truncated["chrom"])) == set(SPLIT["test"])
    _write_predictions(run / "test_predictions.npz", truncated)
    assert _status(run) == "invalid_existing"


def test_rejects_target_mismatch_at_correct_coordinates(tmp_path, monkeypatch) -> None:
    run, _, payload = _make_valid_run(tmp_path, monkeypatch)
    mismatched = {name: values.copy() for name, values in payload.items()}
    mismatched["y_raw"][3] += np.float32(0.25)
    _write_predictions(run / "test_predictions.npz", mismatched)
    assert _status(run) == "invalid_existing"


def test_rejects_prediction_tamper_inconsistent_with_summary(
    tmp_path, monkeypatch
) -> None:
    run, _, payload = _make_valid_run(tmp_path, monkeypatch)
    tampered = {name: values.copy() for name, values in payload.items()}
    tampered["pred_std"][3] += 0.75
    _write_predictions(run / "test_predictions.npz", tampered)
    assert _status(run) == "invalid_existing"


def test_rejects_unexpected_prediction_archive_member(tmp_path, monkeypatch) -> None:
    run, _, payload = _make_valid_run(tmp_path, monkeypatch)
    payload_with_extra = {**payload, "unexpected": np.asarray([1], dtype=np.int8)}
    _write_predictions(run / "test_predictions.npz", payload_with_extra)
    assert _status(run) == "invalid_existing"


def test_rejects_non_restorable_checkpoint_state(tmp_path, monkeypatch) -> None:
    run, checkpoint, _ = _make_valid_run(tmp_path, monkeypatch)
    corrupted = dict(checkpoint)
    corrupted_state = dict(checkpoint["model_state"])
    corrupted_state.pop(next(iter(corrupted_state)))
    corrupted["model_state"] = corrupted_state
    torch.save(corrupted, run / "best.pt")
    assert _status(run) == "invalid_existing"
