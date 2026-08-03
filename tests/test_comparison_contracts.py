"""Synthetic acceptance tests for comparison artifacts and aggregation CLIs."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from epiinsula.backbones import BACKBONES
from scripts import result_contract
from scripts import run_classical_ml as classical


BACKBONE = "simplecnn"
CELL = "gm12878"
FOLD = 0
SEED = 42
SPLIT = {"val": (1,), "test": (0,)}
FREEZE_DIGEST = "a" * 64
PROTOCOL = {
    "variant": "win1m",
    "coarse_half_kb": 700,
    "input_scaling": "train_robust",
    "input_source": "h5_float32",
    "lr": 3e-4,
    "weight_decay": 1e-3,
    "pearson_weight": 0.3,
    "batch_size": 256,
    "max_epochs": 60,
    "patience": 12,
    "loss": "huber_corr",
}


def _write_minimal_h5(
    root: Path,
    *,
    cell: str = CELL,
    chrom: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if chrom is None:
        chrom = np.asarray([0, 0, 0, 0, 1], dtype=np.int16)
    pos = np.arange(chrom.size, dtype=np.int64) * 10_000
    y_raw = np.linspace(-1.5, 2.5, chrom.size, dtype=np.float32)
    path = root / f"data/processed/joint_v8_{cell}_win1m.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("valid_mask", data=np.ones(chrom.size, dtype=bool))
        handle.create_dataset("chrom_id", data=chrom)
        handle.create_dataset("sample_pos", data=pos)
        handle.create_dataset("y", data=y_raw)
    return chrom, pos, y_raw


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_valid_learned_run(tmp_path: Path):
    chrom, pos, y_all = _write_minimal_h5(tmp_path)
    mask = chrom == SPLIT["test"][0]
    y_raw = y_all[mask]
    y_std = y_raw.copy()
    pred_std = np.asarray([-1.0, -0.1, 0.8, 2.0], dtype=np.float64)
    metric = float(np.corrcoef(pred_std, y_std.astype(np.float64))[0, 1])

    model_class, config_class = BACKBONES[BACKBONE]
    model_config = config_class().__dict__.copy()
    model = model_class(config_class(**model_config))
    train_config = {
        "seed": SEED,
        "batch_size": PROTOCOL["batch_size"],
        "lr": PROTOCOL["lr"],
        "weight_decay": PROTOCOL["weight_decay"],
        "max_epochs": PROTOCOL["max_epochs"],
        "patience": PROTOCOL["patience"],
        "warmup_epochs": 2,
        "pearson_weight": PROTOCOL["pearson_weight"],
        "huber_beta": 1.0,
        "grad_clip": 1.0,
        "reverse_aug": True,
        "coarse_half_kb": PROTOCOL["coarse_half_kb"],
        "amp": True,
        "out_dir": "results",
        "tag": f"CMP_{BACKBONE}_F{FOLD}_{CELL}",
        "train_frac": 1.0,
        "init_from": None,
    }
    data_config_summary = {
        "cells": [CELL],
        "variant": PROTOCOL["variant"],
        "coarse_half_kb": PROTOCOL["coarse_half_kb"],
        "epi_channels": list(range(6)),
        "input_scaling": PROTOCOL["input_scaling"],
        "input_source": PROTOCOL["input_source"],
        "input_scaler_max_values_per_channel": 2_000_000,
        "val_chroms": list(SPLIT["val"]),
        "test_chroms": list(SPLIT["test"]),
    }
    data_config_checkpoint = {
        "cells": (CELL,),
        "input_clip": 30.0,
        "use_arcsinh": True,
        "epi_channels": tuple(range(6)),
        "variant": PROTOCOL["variant"],
        "input_scaling": PROTOCOL["input_scaling"],
        "input_source": PROTOCOL["input_source"],
        "input_scaler_max_values_per_channel": 2_000_000,
        "val_chroms": tuple(SPLIT["val"]),
        "test_chroms": tuple(SPLIT["test"]),
    }
    provenance = {"freeze_manifest_sha256": FREEZE_DIGEST}
    y_standardizer = {"mean": {CELL: 0.0}, "std": {CELL: 1.0}}
    input_standardizer = {"sha256": "synthetic-input-standardizer"}
    summary = {
        "backbone": BACKBONE,
        "loss": PROTOCOL["loss"],
        "cells": [CELL],
        "best_epoch": 0,
        "n_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "test": {"per_cell_pearson": {CELL: metric}},
        "model_config": model_config,
        "data_config": data_config_summary,
        "train_config": train_config,
        "y_standardizer": y_standardizer,
        "input_standardizer": input_standardizer,
        "run_provenance": provenance,
    }
    checkpoint = {
        "model_state": model.state_dict(),
        "model_config": model_config,
        "backbone": BACKBONE,
        "data_config": data_config_checkpoint,
        "train_config": train_config,
        "y_standardizer": y_standardizer,
        "input_standardizer": input_standardizer,
        "run_provenance": provenance,
    }
    run = tmp_path / f"results/CMP_{BACKBONE}_F{FOLD}_{CELL}_seed{SEED}"
    run.mkdir(parents=True)
    _write_json(run / "summary.json", summary)
    _write_json(run / "history.json", [{"epoch": 0}])
    torch.save(checkpoint, run / "best.pt")
    np.savez_compressed(
        run / "test_predictions.npz",
        pred_std=pred_std,
        y_std=y_std,
        y_raw=y_raw,
        cell=np.zeros(mask.sum(), dtype=np.int16),
        chrom=chrom[mask],
        pos=pos[mask],
    )
    return run, summary, checkpoint


def _validate(run: Path, root: Path) -> tuple[bool, str]:
    return result_contract.validate_learned_run(
        run,
        root=root,
        backbone=BACKBONE,
        fold=FOLD,
        cell=CELL,
        seed=SEED,
        split=SPLIT,
        protocol=PROTOCOL,
        freeze_digest=FREEZE_DIGEST,
    )


def test_learned_contract_rejects_joint_model_config_tamper(tmp_path) -> None:
    run, summary, checkpoint = _make_valid_learned_run(tmp_path)
    assert _validate(run, tmp_path)[0]
    summary["model_config"]["dropout"] = 0.2
    checkpoint["model_config"] = summary["model_config"].copy()
    _write_json(run / "summary.json", summary)
    torch.save(checkpoint, run / "best.pt")
    valid, reason = _validate(run, tmp_path)
    assert not valid
    assert "registered comparison recipe" in reason


def test_learned_contract_rejects_parameter_count_tamper(tmp_path) -> None:
    run, summary, _ = _make_valid_learned_run(tmp_path)
    assert _validate(run, tmp_path)[0]
    summary["n_parameters"] += 1
    _write_json(run / "summary.json", summary)
    valid, reason = _validate(run, tmp_path)
    assert not valid
    assert "parameter-count mismatch" in reason


def test_learned_contract_rejects_joint_freeze_tamper(tmp_path) -> None:
    run, summary, checkpoint = _make_valid_learned_run(tmp_path)
    assert _validate(run, tmp_path)[0]
    tampered = "b" * 64
    summary["run_provenance"] = {"freeze_manifest_sha256": tampered}
    checkpoint["run_provenance"] = summary["run_provenance"].copy()
    _write_json(run / "summary.json", summary)
    torch.save(checkpoint, run / "best.pt")
    valid, reason = _validate(run, tmp_path)
    assert not valid
    assert "freeze-manifest binding mismatch" in reason


def test_learned_contract_rejects_checkpoint_summary_tamper(tmp_path) -> None:
    run, _, checkpoint = _make_valid_learned_run(tmp_path)
    assert _validate(run, tmp_path)[0]
    checkpoint["input_standardizer"] = {"sha256": "tampered"}
    torch.save(checkpoint, run / "best.pt")
    valid, reason = _validate(run, tmp_path)
    assert not valid
    assert "checkpoint input scaler mismatch" in reason


def test_classical_seed_sets_have_distinct_paths(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(classical, "OUT_DIR", tmp_path)
    assert classical.seed_tag([42, 13, 42]) == "13-42"
    two_seed = classical.fc_path(0, CELL, [13, 42])
    three_seed = classical.fc_path(0, CELL, [13, 42, 99])
    assert two_seed != three_seed
    assert "seeds13-42" in two_seed.name
    assert "seeds13-42-99" in three_seed.name


def test_classical_status_rejects_missing_and_member_mismatch(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(classical, "ROOT", tmp_path)
    monkeypatch.setattr(classical, "OUT_DIR", tmp_path / "results/classical_ml")
    monkeypatch.delenv("EPIINSULA_FREEZE_SHA256", raising=False)
    seeds = (13, 42, 99)
    valid, reason = classical._fold_cell_status(0, CELL, seeds)
    assert not valid
    assert "missing archive" in reason

    _write_minimal_h5(
        tmp_path,
        chrom=np.asarray([0, 10, 14, 19, 20], dtype=np.int16),
    )
    archive = classical.fc_path(0, CELL, seeds)
    archive.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(archive, unexpected=np.asarray([1]))
    valid, reason = classical._fold_cell_status(0, CELL, seeds)
    assert not valid
    assert "archive member set mismatch" in reason


def test_aggregate_comparisons_imports_and_help_exits_cleanly(capsys) -> None:
    module = importlib.import_module("scripts.aggregate_comparisons")
    with pytest.raises(SystemExit) as exc:
        module.main(["--help"])
    assert exc.value.code == 0
    assert "Validate and aggregate learned comparison arms" in capsys.readouterr().out
