#!/usr/bin/env python3
"""Create the frozen clean full-autosome outer-fold training manifest.

This is a retrospective, outcome-unselected *full OOF* evaluation under the
frozen reference CNN recipe.  It does not turn prior model development into a
prospective blind study; that limitation remains explicit.  Unlike the legacy
CV search, every autosome (including chr8) appears in exactly one outer test
fold and each fold chooses a validation chromosome from its outer-training set.
"""
from __future__ import annotations

import os

import argparse
import csv
from functools import lru_cache
import json
import math
import pickle
import shlex
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/job_manifest.tsv"
CELLS = ("h1hesc", "gm12878", "imr90", "k562")
SEEDS = (42, 13, 99)
GRCH38_AUTOSOME_BP = (
    248_956_422, 242_193_529, 198_295_559, 190_214_555, 181_538_259,
    170_805_979, 159_345_973, 145_138_636, 138_394_717, 133_797_422,
    135_086_622, 133_275_309, 114_364_328, 107_043_718, 101_991_189,
    90_338_345, 83_257_441, 80_373_285, 58_617_616, 64_444_167,
    46_709_983, 50_818_468,
)

# Outcome-agnostic groups made by greedy longest-processing-time assignment of
# GRCh38 autosome lengths to five bins. This balances physical test coverage
# (~557-597 Mb/fold) without reading any model outcome. IDs are chr1..22 -> 0..21.
FOLDS = {
    # Validation uses one unique mid-sized chr13-17 chromosome outside that
    # fold's test set; the mapping is fixed here before clean outcomes exist.
    0: {"test": (0, 10, 14, 19, 20), "val": (13,)},
    1: {"test": (1, 8, 13, 18, 21), "val": (14,)},
    2: {"test": (2, 7, 9, 16), "val": (15,)},
    3: {"test": (3, 6, 11, 17), "val": (12,)},
    4: {"test": (4, 5, 12, 15), "val": (16,)},
}


def validate_design() -> None:
    coverage = []
    validation = []
    physical_bp = []
    for fold, split in FOLDS.items():
        if set(split["test"]) & set(split["val"]):
            raise ValueError(f"fold {fold}: outer test overlaps validation")
        coverage.extend(split["test"])
        validation.extend(split["val"])
        physical_bp.append(sum(GRCH38_AUTOSOME_BP[index] for index in split["test"]))
    if sorted(coverage) != list(range(22)):
        raise ValueError(f"outer test folds must partition 22 autosomes: {coverage}")
    if len(set(validation)) != len(FOLDS):
        raise ValueError(f"validation chromosomes must be unique across folds: {validation}")
    if max(physical_bp) - min(physical_bp) > 50_000_000:
        raise ValueError(f"outer physical coverage is unexpectedly imbalanced: {physical_bp}")


def _expected_data_config(cell: str, split: dict) -> dict:
    return {
        "cells": [cell],
        "input_clip": 30.0,
        "use_arcsinh": True,
        "input_scaling": "train_robust",
        "input_source": "h5_float32",
        "input_scaler_max_values_per_channel": 2_000_000,
        "variant": "win1m",
        "coarse_half_kb": 700,
        "epi_channels": list(range(6)),
        "epi_channel_names": [
            "ATAC-seq", "CTCF", "H3K4me1", "H3K4me3", "H3K27ac", "RAD21"
        ],
        "val_chroms": list(split["val"]),
        "test_chroms": list(split["test"]),
    }


def _expected_model_config() -> dict:
    return {
        "n_tracks": 6,
        "width": 128,
        "stem_kernel": 7,
        "block_kernel": 3,
        "dilations": [1, 2, 4, 8, 16, 32, 64, 128],
        "dropout": 0.3,
        "head_hidden": 192,
        "residual": True,
    }


def _expected_train_config(fold: int, cell: str, seed: int) -> dict:
    return {
        "seed": seed,
        "batch_size": 256,
        "lr": 3e-4,
        "weight_decay": 1e-3,
        "max_epochs": 60,
        "patience": 12,
        "warmup_epochs": 2,
        "pearson_weight": 0.3,
        "huber_beta": 1.0,
        "grad_clip": 1.0,
        "reverse_aug": True,
        "coarse_half_kb": 700,
        "amp": True,
        "out_dir": "results",
        "tag": f"OOF_F{fold}_{cell}",
        "train_frac": 1.0,
        "init_from": None,
    }


def _expected_checkpoint_data_config(cell: str, split: dict) -> dict:
    return {
        "cells": (cell,),
        "input_clip": 30.0,
        "use_arcsinh": True,
        "epi_channels": tuple(range(6)),
        "variant": "win1m",
        "input_scaling": "train_robust",
        "input_source": "h5_float32",
        "input_scaler_max_values_per_channel": 2_000_000,
        "val_chroms": tuple(split["val"]),
        "test_chroms": tuple(split["test"]),
    }


def _strictly_restore_model(checkpoint: dict) -> bool:
    """Prove that the declared reference architecture accepts every saved tensor."""
    from epiinsula.model import DilatedISRegressor, ModelConfig

    state = checkpoint.get("model_state")
    config = checkpoint.get("model_config")
    if not isinstance(state, dict) or not state or not isinstance(config, dict):
        return False
    model = DilatedISRegressor(ModelConfig(**config))
    incompatible = model.load_state_dict(state, strict=True)
    return not incompatible.missing_keys and not incompatible.unexpected_keys


@lru_cache(maxsize=32)
def _frozen_h5_test_arrays(
    root_string: str,
    cell: str,
    test_chroms: tuple[int, ...],
    h5_size_bytes: int,
    h5_mtime_ns: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the exact valid held-out rows from a stat-identified frozen HDF5."""
    del h5_size_bytes, h5_mtime_ns  # included in the cache key by design
    path = Path(root_string) / f"data/processed/joint_v8_{cell}_win1m.h5"
    with h5py.File(path, "r") as handle:
        required = ("chrom_id", "sample_pos", "y", "valid_mask")
        if any(name not in handle for name in required):
            raise ValueError(f"frozen HDF5 is missing prediction-index data: {path}")
        if any(handle[name].ndim != 1 for name in required):
            raise ValueError(f"frozen HDF5 prediction-index arrays must be one-dimensional: {path}")
        lengths = {int(handle[name].shape[0]) for name in required}
        if len(lengths) != 1:
            raise ValueError(f"frozen HDF5 prediction-index lengths disagree: {path}")
        chrom_all = handle["chrom_id"][:].astype(np.int16)
        valid = handle["valid_mask"][:].astype(bool)
        rows = np.flatnonzero(valid & np.isin(chrom_all, test_chroms))
        if rows.size == 0:
            raise ValueError(f"frozen HDF5 has no held-out rows for {cell}/{test_chroms}")
        chrom = chrom_all[rows]
        pos = handle["sample_pos"][rows].astype(np.int64)
        y_raw = handle["y"][rows].astype(np.float32)
    if not np.isfinite(y_raw).all():
        raise ValueError(f"frozen HDF5 has non-finite held-out targets for {cell}")
    for values in (chrom, pos, y_raw):
        values.setflags(write=False)
    return chrom, pos, y_raw


def _prediction_archive_matches_h5(
    path: Path,
    *,
    cell: str,
    split: dict,
    y_mean: float,
    y_std: float,
    expected_pearsons: tuple[float, ...],
) -> bool:
    """Require exact held-out rows and recorded metrics to match the archive."""
    h5_path = ROOT / f"data/processed/joint_v8_{cell}_win1m.h5"
    stat = h5_path.stat()
    expected_chrom, expected_pos, expected_y_raw = _frozen_h5_test_arrays(
        str(ROOT.resolve()),
        cell,
        tuple(int(value) for value in split["test"]),
        int(stat.st_size),
        int(stat.st_mtime_ns),
    )
    expected_y_std = ((expected_y_raw - y_mean) / y_std).astype(np.float32)
    expected_cell = np.zeros(expected_y_raw.shape[0], dtype=np.int16)
    required = ("pred_std", "y_std", "y_raw", "cell", "chrom", "pos")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(required):
            return False
        arrays = {name: np.asarray(archive[name]) for name in required}
    n_expected = expected_y_raw.shape[0]
    if any(values.ndim != 1 or values.shape[0] != n_expected for values in arrays.values()):
        return False
    if arrays["pred_std"].dtype.kind != "f" or not np.isfinite(arrays["pred_std"]).all():
        return False
    if arrays["y_std"].dtype.kind != "f" or arrays["y_raw"].dtype.kind != "f":
        return False
    if any(arrays[name].dtype.kind not in "iu" for name in ("cell", "chrom", "pos")):
        return False
    identities_match = (
        np.array_equal(arrays["chrom"], expected_chrom)
        and np.array_equal(arrays["pos"], expected_pos)
        and np.array_equal(arrays["cell"], expected_cell)
        and np.array_equal(arrays["y_raw"], expected_y_raw)
        and np.array_equal(arrays["y_std"], expected_y_std)
    )
    if not identities_match:
        return False
    pred = arrays["pred_std"].astype(np.float64)
    target = arrays["y_std"].astype(np.float64)
    if pred.size < 3 or pred.std() == 0 or target.std() == 0:
        return False
    observed_pearson = float(np.corrcoef(pred, target)[0, 1])
    return math.isfinite(observed_pearson) and all(
        math.isclose(observed_pearson, value, rel_tol=1e-10, abs_tol=1e-10)
        for value in expected_pearsons
    )


def expected_status(
    out_dir: Path,
    split: dict,
    *,
    fold: int,
    cell: str,
    seed: int,
) -> str:
    required = {
        name: out_dir / name
        for name in ("summary.json", "best.pt", "history.json", "test_predictions.npz")
    }
    present = {name: path.is_file() and path.stat().st_size > 0 for name, path in required.items()}
    if not any(present.values()):
        return "pending"
    if not all(present.values()):
        return "invalid_existing"
    try:
        summary = json.loads(required["summary.json"].read_text(encoding="utf-8"))
        history = json.loads(required["history.json"].read_text(encoding="utf-8"))
        from epiinsula.checkpoint import load_checkpoint

        checkpoint = load_checkpoint(required["best.pt"], map_location="cpu")
        dc = summary["data_config"]
        mc = summary["model_config"]
        tc = summary["train_config"]
        provenance = summary["run_provenance"]
        test = summary["test"]
        expected_freeze = os.environ.get("EPIINSULA_FREEZE_SHA256")
        metrics = [
            summary.get("val_macro_pearson"),
            test.get("macro_pearson"),
            test.get("pooled_pearson"),
            test.get("per_cell_pearson", {}).get(cell),
        ]
        expected_dc = _expected_data_config(cell, split)
        expected_mc = _expected_model_config()
        expected_tc = _expected_train_config(fold, cell, seed)
        y_standardizer = summary.get("y_standardizer", {})
        y_mean = y_standardizer.get("mean", {}).get(cell)
        y_std = y_standardizer.get("std", {}).get(cell)
        valid = (
            isinstance(history, list)
            and len(history) > 0
            and isinstance(summary.get("best_epoch"), int)
            and 0 <= summary["best_epoch"] < len(history)
            and summary.get("cells") == [cell]
            and summary.get("n_parameters") == 583_681
            and dc == expected_dc
            and mc == expected_mc
            and tc == expected_tc
            and isinstance(summary.get("input_standardizer"), dict)
            and bool(summary["input_standardizer"].get("sha256"))
            and isinstance(y_mean, (int, float))
            and math.isfinite(y_mean)
            and isinstance(y_std, (int, float))
            and math.isfinite(y_std)
            and y_std > 0
            and bool(provenance.get("source_sha256"))
            and (
                expected_freeze is None
                or provenance.get("freeze_manifest_sha256") == expected_freeze
            )
            and all(isinstance(value, (int, float)) and math.isfinite(value) for value in metrics)
            and isinstance(checkpoint.get("model_state"), dict)
            and bool(checkpoint["model_state"])
            and checkpoint.get("model_config") == {
                **expected_mc,
                "dilations": tuple(expected_mc["dilations"]),
            }
            and checkpoint.get("data_config")
            == _expected_checkpoint_data_config(cell, split)
            and checkpoint.get("train_config") == expected_tc
            and checkpoint.get("y_standardizer") == y_standardizer
            and isinstance(checkpoint.get("input_standardizer"), dict)
            and checkpoint["input_standardizer"].get("sha256")
            == summary["input_standardizer"]["sha256"]
            and checkpoint.get("run_provenance") == provenance
            and _strictly_restore_model(checkpoint)
        )
        valid = valid and _prediction_archive_matches_h5(
            required["test_predictions.npz"],
            cell=cell,
            split=split,
            y_mean=float(y_mean),
            y_std=float(y_std),
            expected_pearsons=(
                float(test["per_cell_pearson"][cell]),
                float(test["macro_pearson"]),
                float(test["pooled_pearson"]),
            ),
        )
        valid = valid and zipfile.is_zipfile(required["best.pt"])
    except (
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        EOFError,
        RuntimeError,
        OSError,
        IndexError,
        pickle.UnpicklingError,
        json.JSONDecodeError,
        zipfile.BadZipFile,
    ):
        return "invalid_existing"
    return "done" if valid else "invalid_existing"


def command(cell: str, seed: int, fold: int, split: dict) -> list[str]:
    tag = f"OOF_F{fold}_{cell}"
    return [
        "python3", "-m", "epiinsula.train",
        "--cells", cell,
        "--seed", str(seed),
        "--variant", "win1m",
        "--coarse-half-kb", "700",
        "--lr", "3e-4",
        "--dropout", "0.3",
        "--weight-decay", "1e-3",
        "--width", "128",
        "--patience", "12",
        "--input-scaling", "train_robust",
        "--input-source", "h5_float32",
        "--val-chroms", *map(str, split["val"]),
        "--test-chroms", *map(str, split["test"]),
        "--tag", tag,
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    validate_design()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    job_id = 0
    for fold, split in FOLDS.items():
        for cell in CELLS:
            for seed in SEEDS:
                job_id += 1
                tag = f"OOF_F{fold}_{cell}"
                out_dir = ROOT / f"results/{tag}_seed{seed}"
                cmd = command(cell, seed, fold, split)
                rows.append({
                    "job_id": f"{job_id:03d}",
                    "fold": fold,
                    "cell": cell,
                    "seed": seed,
                    "val_chroms": ",".join(map(str, split["val"])),
                    "test_chroms": ",".join(map(str, split["test"])),
                    "out_dir": str(out_dir.relative_to(ROOT)),
                    "status": expected_status(
                        out_dir, split, fold=fold, cell=cell, seed=seed
                    ),
                    "command": shlex.join(cmd),
                })
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    counts = {status: sum(row["status"] == status for row in rows)
              for status in sorted({row["status"] for row in rows})}
    print(f"wrote {OUT} rows={len(rows)} status={counts}")
    print("design=retrospective full-OOF; not prospective blind validation")
    return 1 if counts.get("invalid_existing", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
