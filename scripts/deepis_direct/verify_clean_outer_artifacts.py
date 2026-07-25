#!/usr/bin/env python3
"""Strict provenance/integrity gate for the frozen clean outer-CV matrix.

This script does not compute scientific estimands.  It must pass before the
separately frozen ``analyze_clean_outer_oof.py`` is allowed to aggregate the
60 expected runs.
"""
from __future__ import annotations

import os

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.deepis_direct.make_clean_outer_manifest import CELLS, FOLDS, SEEDS
from src.deepis_direct.model import DilatedISRegressor, ModelConfig


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
CV_DIR = ROOT / "results/deepis_direct/clean_outer_cv"
FREEZE_PATH = CV_DIR / "freeze_manifest.json"
ANALYSIS_FREEZE_PATH = CV_DIR / "analysis_freeze.json"
ARTIFACT_GATE_FREEZE_PATH = CV_DIR / "artifact_gate_freeze.json"
JOB_MANIFEST_PATH = CV_DIR / "job_manifest.tsv"
FINAL_REPORT = CV_DIR / "clean_outer_artifact_preflight.json"
PARTIAL_REPORT = CV_DIR / "clean_outer_artifact_preflight_partial.json"
EXPECTED_RUNS = len(FOLDS) * len(CELLS) * len(SEEDS)
EXPECTED_NPZ_KEYS = {"pred_std", "y_std", "y_raw", "cell", "chrom", "pos"}
RUN_SOURCE_FILES = (
    "src/deepis_direct/train.py",
    "src/deepis_direct/data.py",
    "src/deepis_direct/model.py",
)


def canonical_sha256(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def arrays_sha256(*arrays: np.ndarray) -> str:
    """Hash array identity including dtype, shape and contiguous bytes."""
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(json.dumps(value.shape, separators=(",", ":")).encode("ascii"))
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def normalized(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): normalized(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [normalized(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def add_check(errors: list[str], condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected JSON object in {path}")
    return payload


def expected_source_hashes(freeze: dict) -> dict[str, str]:
    return {
        path: freeze["source_files"][path]["sha256"]
        for path in RUN_SOURCE_FILES
    }


def audit_global_state(deep_h5_hash: bool) -> tuple[dict, dict, list[str], dict]:
    errors: list[str] = []
    if not FREEZE_PATH.exists():
        raise SystemExit(
            f"missing input freeze manifest: {FREEZE_PATH}\n"
            "run scripts/deepis_direct/write_clean_freeze_manifest.py first "
            "(see REPRODUCE.md section 3)")
    freeze = load_json(FREEZE_PATH)
    stored_freeze_digest = freeze.get("manifest_sha256")
    freeze_body = {key: value for key, value in freeze.items() if key != "manifest_sha256"}
    observed_freeze_digest = canonical_sha256(freeze_body)
    add_check(
        errors,
        stored_freeze_digest == observed_freeze_digest,
        "freeze_manifest.json self-digest mismatch",
    )

    current_source_hashes: dict[str, str] = {}
    for relative, record in freeze.get("source_files", {}).items():
        path = ROOT / relative
        if not path.exists():
            errors.append(f"missing frozen source: {relative}")
            continue
        observed = file_sha256(path)
        current_source_hashes[relative] = observed
        add_check(errors, observed == record.get("sha256"), f"source hash drift: {relative}")

    h5_checks: dict[str, dict] = {}
    for relative, record in freeze.get("input_files", {}).items():
        path = ROOT / relative
        current = {"exists": path.exists()}
        h5_checks[relative] = current
        if not path.exists():
            errors.append(f"missing frozen HDF5: {relative}")
            continue
        stat = path.stat()
        current.update({"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        add_check(errors, stat.st_size == record.get("size_bytes"), f"HDF5 size drift: {relative}")
        add_check(errors, stat.st_mtime_ns == record.get("mtime_ns"), f"HDF5 mtime drift: {relative}")
        if deep_h5_hash:
            current["sha256"] = file_sha256(path)
            add_check(errors, current["sha256"] == record.get("sha256"), f"HDF5 hash drift: {relative}")

    freeze_gates = ANALYSIS_FREEZE_PATH.exists() and ARTIFACT_GATE_FREEZE_PATH.exists()
    if not freeze_gates:
        print('note: analysis_freeze.json / artifact_gate_freeze.json absent -- the\n'
              '      freeze-drift gates are skipped.  They compare a replay against the\n'
              '      frozen release and are inert on a fresh reproduction.')
        analysis_hashes = {}
    else:
        analysis_freeze = load_json(ANALYSIS_FREEZE_PATH)
        add_check(
            errors,
            analysis_freeze.get("input_freeze_manifest_sha256") == stored_freeze_digest,
            "analysis freeze points to a different input freeze manifest",
        )
        analysis_hashes: dict[str, str] = {}
        for relative, expected in analysis_freeze.get("analysis_source_sha256", {}).items():
            path = ROOT / relative
            if not path.exists():
                errors.append(f"missing frozen analysis source: {relative}")
                continue
            observed = file_sha256(path)
            analysis_hashes[relative] = observed
            add_check(errors, observed == expected, f"analysis source hash drift: {relative}")

        artifact_gate_freeze = load_json(ARTIFACT_GATE_FREEZE_PATH)
        add_check(
            errors,
            artifact_gate_freeze.get("input_freeze_manifest_logical_sha256") == stored_freeze_digest,
            "artifact gate points to a different input freeze manifest",
        )
        add_check(
            errors,
            artifact_gate_freeze.get("input_freeze_manifest_file_sha256") == file_sha256(FREEZE_PATH),
            "artifact gate input-freeze file hash mismatch",
        )
        add_check(
            errors,
            artifact_gate_freeze.get("analysis_freeze_file_sha256") == file_sha256(ANALYSIS_FREEZE_PATH),
            "artifact gate analysis-freeze file hash mismatch",
        )
        artifact_gate_hashes: dict[str, str] = {}
        for relative, expected in artifact_gate_freeze.get("source_sha256", {}).items():
            path = ROOT / relative
            if not path.exists():
                errors.append(f"missing frozen artifact-gate source: {relative}")
                continue
            observed = file_sha256(path)
            artifact_gate_hashes[relative] = observed
            add_check(errors, observed == expected, f"artifact-gate source hash drift: {relative}")

    job_rows: dict[tuple[int, str, int], dict] = {}
    with JOB_MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            key = (int(row["fold"]), row["cell"], int(row["seed"]))
            if key in job_rows:
                errors.append(f"duplicate job manifest identity: {key}")
            job_rows[key] = row
    add_check(errors, len(job_rows) == EXPECTED_RUNS, f"job manifest has {len(job_rows)} rows, expected {EXPECTED_RUNS}")
    for fold, split in FOLDS.items():
        for cell in CELLS:
            for seed in SEEDS:
                key = (fold, cell, seed)
                row = job_rows.get(key)
                if row is None:
                    errors.append(f"missing job manifest row: {key}")
                    continue
                expected_dir = f"results/deepis_direct/CLEAN_OOF_F{fold}_{cell}_seed{seed}"
                add_check(errors, row.get("out_dir") == expected_dir, f"job out_dir mismatch: {key}")
                add_check(errors, row.get("val_chroms") == ",".join(map(str, split["val"])), f"job val split mismatch: {key}")
                add_check(errors, row.get("test_chroms") == ",".join(map(str, split["test"])), f"job test split mismatch: {key}")
                command = row.get("command", "")
                add_check(errors, "--input-scaling train_robust" in command, f"job lacks clean scaler mode: {key}")
                add_check(errors, "--input-source h5_float32" in command, f"job lacks HDF5 input mode: {key}")

    status_counts: dict[str, int] = {}
    for row in job_rows.values():
        status = row.get("status", "")
        status_counts[status] = status_counts.get(status, 0) + 1
        add_check(errors, status in {"pending", "done"}, f"unsafe job manifest status: {status!r}")

    global_details = {
        "freeze_manifest_sha256": stored_freeze_digest,
        "observed_freeze_manifest_sha256": observed_freeze_digest,
        "current_source_sha256": current_source_hashes,
        "analysis_source_sha256": analysis_hashes,
        "artifact_gate_source_sha256": artifact_gate_hashes,
        "h5_checks": h5_checks,
        "job_manifest_rows": len(job_rows),
        "job_status_counts": status_counts,
    }
    return freeze, analysis_freeze, errors, global_details


def audit_scaler(summary: dict, cell: str, fold: int, freeze: dict, errors: list[str]) -> dict:
    split = FOLDS[fold]
    record = summary.get("input_standardizer")
    if not isinstance(record, dict):
        errors.append("missing input_standardizer")
        return {}
    stored_digest = record.get("sha256")
    digest_body = {key: value for key, value in record.items() if key != "sha256"}
    add_check(errors, stored_digest == canonical_sha256(digest_body), "input_standardizer digest mismatch")
    add_check(errors, record.get("method") == "h5_train_coarse_even_by_chrom_v1", "input scaler method mismatch")

    centers = record.get("center", {}).get(cell, {})
    scales = record.get("scale", {}).get(cell, {})
    add_check(errors, set(centers) == {str(i) for i in range(6)}, "input scaler center channels mismatch")
    add_check(errors, set(scales) == {str(i) for i in range(6)}, "input scaler scale channels mismatch")
    for channel, value in centers.items():
        add_check(errors, finite_number(value), f"non-finite input center channel {channel}")
    for channel, value in scales.items():
        add_check(errors, finite_number(value) and float(value) > 0, f"invalid input scale channel {channel}")

    provenance = record.get("provenance", {}).get(cell)
    if not isinstance(provenance, dict):
        errors.append(f"missing input scaler provenance for {cell}")
        return {}
    expected_train = sorted(set(range(22)) - set(split["val"]) - set(split["test"]))
    add_check(errors, provenance.get("train_chrom_ids") == expected_train, "input scaler train chromosomes mismatch")
    add_check(errors, provenance.get("val_chrom_ids") == list(split["val"]), "input scaler val chromosomes mismatch")
    add_check(errors, provenance.get("test_chrom_ids") == list(split["test"]), "input scaler test chromosomes mismatch")
    counts = provenance.get("sample_windows_by_chrom", {})
    add_check(errors, {int(key) for key in counts} == set(expected_train), "input scaler sampled chromosome set mismatch")
    add_check(errors, all(int(value) > 0 for value in counts.values()), "input scaler has non-positive sample count")
    add_check(errors, sum(int(value) for value in counts.values()) == provenance.get("sample_windows"), "input scaler sample count mismatch")

    input_relative = f"data/processed/joint_v8_{cell}_win1m.h5"
    input_record = freeze["input_files"].get(input_relative, {})
    expected_h5 = (ROOT / input_relative).resolve()
    add_check(errors, Path(provenance.get("h5_path", "")).resolve() == expected_h5, "input scaler HDF5 path mismatch")
    add_check(errors, provenance.get("h5_size_bytes") == input_record.get("size_bytes"), "input scaler HDF5 size mismatch")
    add_check(errors, provenance.get("h5_mtime_ns") == input_record.get("mtime_ns"), "input scaler HDF5 mtime mismatch")
    coarse_bins = int(freeze["h5_schema"][cell]["X_coarse_shape"][-1])
    add_check(
        errors,
        provenance.get("values_per_channel") == provenance.get("sample_windows", -1) * coarse_bins,
        "input scaler values_per_channel mismatch",
    )

    manifest_text = provenance.get("input_scaler_manifest_path")
    if not manifest_text:
        errors.append("missing input scaler manifest path")
        return provenance
    manifest_path = Path(manifest_text)
    if not manifest_path.exists():
        errors.append(f"missing input scaler manifest: {manifest_path}")
        return provenance
    manifest = load_json(manifest_path)
    manifest_digest = manifest.get("sha256")
    manifest_body = {key: value for key, value in manifest.items() if key != "sha256"}
    add_check(errors, manifest_digest == canonical_sha256(manifest_body), "input scaler manifest logical digest mismatch")
    add_check(errors, provenance.get("input_scaler_manifest_sha256") == manifest_digest, "recorded scaler manifest digest mismatch")
    add_check(errors, manifest.get("method") == record.get("method"), "scaler manifest method mismatch")
    add_check(errors, manifest.get("cell") == cell, "scaler manifest cell mismatch")
    add_check(errors, manifest.get("variant") == "win1m", "scaler manifest variant mismatch")
    add_check(errors, normalized(manifest.get("center")) == normalized(centers), "scaler manifest centers mismatch")
    add_check(errors, normalized(manifest.get("scale")) == normalized(scales), "scaler manifest scales mismatch")
    for key, value in manifest.get("provenance", {}).items():
        add_check(errors, normalized(provenance.get(key)) == normalized(value), f"scaler manifest provenance mismatch: {key}")
    return {
        "input_standardizer_sha256": stored_digest,
        "scaler_manifest_logical_sha256": manifest_digest,
        "scaler_manifest_path": str(manifest_path),
    }


def audit_run(run: Path, cell: str, fold: int, seed: int, freeze: dict) -> dict:
    errors: list[str] = []
    split = FOLDS[fold]
    required = ["summary.json", "history.json", "best.pt", "test_predictions.npz"]
    for name in required:
        path = run / name
        add_check(errors, path.exists() and path.stat().st_size > 0, f"missing/empty {name}")
    if errors:
        return {"run_dir": str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run), "pass": False, "errors": errors}

    try:
        summary = load_json(run / "summary.json")
        history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    except Exception as exc:
        return {"run_dir": str(run), "pass": False, "errors": [f"JSON load failed: {type(exc).__name__}: {exc}"]}

    expected_tag = f"CLEAN_OOF_F{fold}_{cell}"
    dc = summary.get("data_config", {})
    tc = summary.get("train_config", {})
    mc = summary.get("model_config", {})
    add_check(errors, summary.get("cells") == [cell], "summary cell mismatch")
    add_check(errors, dc.get("cells") == [cell], "data_config cell mismatch")
    add_check(errors, tc.get("seed") == seed, "train_config seed mismatch")
    add_check(errors, tc.get("tag") == expected_tag, "train_config tag mismatch")
    add_check(errors, dc.get("input_scaling") == "train_robust", "non-clean input scaling")
    add_check(errors, dc.get("input_source") == "h5_float32", "non-HDF5 formal input source")
    add_check(errors, dc.get("variant") == "win1m", "data variant mismatch")
    add_check(errors, dc.get("coarse_half_kb") == 700, "coarse crop mismatch")
    add_check(errors, dc.get("epi_channels") == list(range(6)), "epigenomic channel set mismatch")
    add_check(errors, dc.get("val_chroms") == list(split["val"]), "validation chromosome mismatch")
    add_check(errors, dc.get("test_chroms") == list(split["test"]), "test chromosome mismatch")
    add_check(errors, tc.get("patience") == 12, "patience mismatch")
    add_check(errors, abs(float(tc.get("lr", float("nan"))) - 3e-4) < 1e-15, "learning-rate mismatch")
    add_check(errors, abs(float(tc.get("weight_decay", float("nan"))) - 1e-3) < 1e-15, "weight-decay mismatch")
    add_check(errors, mc.get("width") == 128, "model width mismatch")
    add_check(errors, abs(float(mc.get("dropout", float("nan"))) - 0.3) < 1e-15, "dropout mismatch")
    add_check(errors, finite_number(summary.get("wall_time_sec")) and float(summary["wall_time_sec"]) > 0, "invalid run wall time")

    run_provenance = summary.get("run_provenance", {})
    source_hashes = run_provenance.get("source_sha256")
    add_check(errors, source_hashes == expected_source_hashes(freeze), "run source hashes do not match freeze")
    add_check(errors, run_provenance.get("cwd") == str(ROOT), "run cwd mismatch")
    add_check(errors, run_provenance.get("python") == freeze["environment"].get("python"), "run Python version mismatch")
    add_check(errors, run_provenance.get("torch") == freeze["environment"].get("torch"), "run PyTorch version mismatch")
    add_check(errors, run_provenance.get("numpy") == freeze["environment"].get("numpy"), "run NumPy version mismatch")

    scaler_details = audit_scaler(summary, cell, fold, freeze, errors)
    y_record = summary.get("y_standardizer", {})
    try:
        y_mean = float(y_record["mean"][cell])
        y_std = float(y_record["std"][cell])
        add_check(errors, math.isfinite(y_mean), "non-finite target mean")
        add_check(errors, math.isfinite(y_std) and y_std > 0, "invalid target standard deviation")
    except (KeyError, TypeError, ValueError):
        y_mean, y_std = float("nan"), float("nan")
        errors.append("invalid target standardizer record")

    if not isinstance(history, list) or not history:
        errors.append("history must be a non-empty list")
    else:
        for expected_epoch, row in enumerate(history):
            add_check(errors, row.get("epoch") == expected_epoch, f"history epoch discontinuity at {expected_epoch}")
            for key in ("lr", "train_loss", "val_macro_pearson", "val_pooled_pearson"):
                add_check(errors, finite_number(row.get(key)), f"non-finite history value: epoch={expected_epoch} {key}")
        values = [float(row["val_macro_pearson"]) for row in history]
        best_epoch = int(np.argmax(values))
        add_check(errors, summary.get("best_epoch") == best_epoch, "summary best_epoch does not match history")
        add_check(errors, abs(float(summary.get("val_macro_pearson", float("nan"))) - values[best_epoch]) < 1e-12, "summary best validation metric mismatch")
        max_epochs = int(tc.get("max_epochs", 0))
        patience = int(tc.get("patience", 0))
        add_check(errors, len(history) <= max_epochs, "history exceeds max_epochs")
        if len(history) < max_epochs:
            add_check(errors, len(history) == best_epoch + patience + 1, "early-stop history length mismatch")

    try:
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        required_checkpoint = {
            "model_state", "model_config", "data_config", "train_config",
            "y_standardizer", "input_standardizer", "run_provenance",
        }
        add_check(errors, set(checkpoint) == required_checkpoint, "checkpoint key set mismatch")
        add_check(errors, normalized(checkpoint.get("model_config")) == normalized(mc), "checkpoint model_config mismatch")
        checkpoint_dc = checkpoint.get("data_config", {})
        summary_dc_subset = {key: dc.get(key) for key in checkpoint_dc}
        add_check(errors, normalized(checkpoint_dc) == normalized(summary_dc_subset), "checkpoint data_config mismatch")
        add_check(errors, normalized(checkpoint.get("train_config")) == normalized(tc), "checkpoint train_config mismatch")
        add_check(errors, normalized(checkpoint.get("y_standardizer")) == normalized(y_record), "checkpoint target scaler mismatch")
        add_check(errors, normalized(checkpoint.get("input_standardizer")) == normalized(summary.get("input_standardizer")), "checkpoint input scaler mismatch")
        add_check(errors, normalized(checkpoint.get("run_provenance")) == normalized(run_provenance), "checkpoint run provenance mismatch")
        model = DilatedISRegressor(ModelConfig(**checkpoint["model_config"]))
        model.load_state_dict(checkpoint["model_state"], strict=True)
        add_check(errors, model.count_parameters() == summary.get("n_parameters"), "checkpoint parameter count mismatch")
        add_check(
            errors,
            all(not tensor.is_floating_point() or bool(torch.isfinite(tensor).all()) for tensor in checkpoint["model_state"].values()),
            "checkpoint contains non-finite parameters/buffers",
        )
    except Exception as exc:
        errors.append(f"checkpoint validation failed: {type(exc).__name__}: {exc}")

    prediction_details: dict[str, Any] = {}
    try:
        with np.load(run / "test_predictions.npz") as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        add_check(errors, set(arrays) == EXPECTED_NPZ_KEYS, "prediction archive key set mismatch")
        lengths = {key: len(value) for key, value in arrays.items()}
        n_test = next(iter(lengths.values())) if lengths else 0
        add_check(errors, n_test > 0 and len(set(lengths.values())) == 1, "prediction array length mismatch/empty")
        for key, values in arrays.items():
            if values.dtype.kind in "fc":
                add_check(errors, bool(np.isfinite(values).all()), f"non-finite prediction array: {key}")
        keys = np.rec.fromarrays([arrays["chrom"].astype(np.int64), arrays["pos"].astype(np.int64)])
        add_check(errors, len(np.unique(keys)) == n_test, "duplicate prediction loci")
        add_check(errors, set(np.unique(arrays["chrom"]).tolist()) == set(split["test"]), "prediction chromosome set mismatch")
        add_check(errors, np.unique(arrays["cell"]).tolist() == [0], "single-cell prediction cell ids mismatch")
        add_check(errors, bool((arrays["pos"] >= 0).all()), "negative genomic positions")
        add_check(errors, bool((arrays["pos"] % 10_000 == 0).all()), "prediction positions are off the 10 kb grid")
        reconstructed_y_std = (arrays["y_raw"].astype(np.float64) - y_mean) / y_std
        y_standardization_max_error = float(np.max(np.abs(reconstructed_y_std - arrays["y_std"].astype(np.float64))))
        add_check(errors, y_standardization_max_error <= 2e-6, "saved y_std does not match target standardizer")
        observed_pearson = float(np.corrcoef(arrays["pred_std"].astype(np.float64), arrays["y_std"].astype(np.float64))[0, 1])
        test_record = summary.get("test", {})
        claimed_values = [
            test_record.get("per_cell_pearson", {}).get(cell),
            test_record.get("macro_pearson"),
            test_record.get("pooled_pearson"),
        ]
        for claimed in claimed_values:
            add_check(errors, finite_number(claimed) and abs(float(claimed) - observed_pearson) < 1e-12, "saved prediction Pearson mismatch")
        prediction_details = {
            "n_test": n_test,
            "chromosome_counts": {
                str(int(chrom)): int((arrays["chrom"] == chrom).sum())
                for chrom in np.unique(arrays["chrom"])
            },
            "recomputed_pearson": observed_pearson,
            "y_standardization_max_abs_error": y_standardization_max_error,
            "coordinate_sha256": arrays_sha256(arrays["chrom"], arrays["pos"]),
            "target_sha256": arrays_sha256(arrays["y_std"], arrays["y_raw"]),
        }
    except Exception as exc:
        errors.append(f"prediction validation failed: {type(exc).__name__}: {exc}")

    relative_run = str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run)
    return {
        "run_dir": relative_run,
        "cell": cell,
        "fold": fold,
        "seed": seed,
        "pass": not errors,
        "errors": errors,
        "best_epoch": summary.get("best_epoch"),
        "val_macro_pearson": summary.get("val_macro_pearson"),
        "wall_time_sec": summary.get("wall_time_sec"),
        "target_standardizer": {"mean": y_mean, "std": y_std},
        "scaler": scaler_details,
        "predictions": prediction_details,
        "artifact_sha256": {
            name: file_sha256(run / name)
            for name in required
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--completed-only",
        action="store_true",
        help="audit only existing completed runs; never emits the final pass signal",
    )
    parser.add_argument(
        "--deep-h5-hash",
        action="store_true",
        help="recompute all four large HDF5 SHA-256 digests",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    started = time.perf_counter()
    freeze, analysis_freeze, global_errors, global_details = audit_global_state(args.deep_h5_hash)
    run_reports = []
    missing = []
    completed_count = 0
    for fold in sorted(FOLDS):
        for cell in CELLS:
            for seed in SEEDS:
                run = ROOT / f"results/deepis_direct/CLEAN_OOF_F{fold}_{cell}_seed{seed}"
                if not (run / "summary.json").exists():
                    missing.append(str(run.relative_to(ROOT)))
                    if args.completed_only:
                        continue
                    run_reports.append({
                        "run_dir": str(run.relative_to(ROOT)),
                        "cell": cell,
                        "fold": fold,
                        "seed": seed,
                        "pass": False,
                        "errors": ["missing completed run"],
                    })
                    continue
                completed_count += 1
                run_reports.append(audit_run(run, cell, fold, seed, freeze))

    complete_matrix = not missing and len(run_reports) == EXPECTED_RUNS
    if complete_matrix and global_details.get("job_status_counts") != {"done": EXPECTED_RUNS}:
        global_errors.append("complete output matrix does not have 60 done job-manifest rows")

    grouped: dict[tuple[int, str], list[dict]] = {}
    for item in run_reports:
        if item.get("predictions") and item.get("scaler"):
            grouped.setdefault((item["fold"], item["cell"]), []).append(item)
    for key, items in grouped.items():
        if len(items) < 2:
            continue
        comparisons = {
            "input scaler digest": [item["scaler"].get("input_standardizer_sha256") for item in items],
            "target standardizer": [item.get("target_standardizer") for item in items],
            "coordinate identity": [item["predictions"].get("coordinate_sha256") for item in items],
            "target-array identity": [item["predictions"].get("target_sha256") for item in items],
        }
        for label, values in comparisons.items():
            if len({json.dumps(value, sort_keys=True) for value in values}) != 1:
                global_errors.append(f"cross-seed {label} mismatch: fold={key[0]} cell={key[1]}")

    run_failures = [report for report in run_reports if not report["pass"]]
    partial_checks_pass = not global_errors and not run_failures and completed_count > 0
    final_pass = complete_matrix and partial_checks_pass and not args.completed_only
    report = {
        "purpose": "read-only provenance/integrity gate before frozen clean OOF analysis",
        "scientific_status": "retrospective internal OOF, not prospective blind validation",
        "mode": "completed_only_diagnostic" if args.completed_only else "complete_matrix_required",
        "deep_h5_hash": bool(args.deep_h5_hash),
        "input_freeze_manifest_sha256": freeze.get("manifest_sha256"),
        "analysis_freeze": analysis_freeze,
        "global": global_details,
        "global_errors": global_errors,
        "expected_runs": EXPECTED_RUNS,
        "audited_runs": completed_count,
        "run_report_entries": len(run_reports),
        "missing_runs": missing,
        "failed_runs": len(run_failures),
        "complete_matrix": complete_matrix,
        "partial_checks_pass": partial_checks_pass,
        "pass": final_pass,
        "runs": run_reports,
        "elapsed_sec": time.perf_counter() - started,
    }
    output = args.output
    if output is None:
        output = PARTIAL_REPORT if args.completed_only else FINAL_REPORT
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "mode": report["mode"],
        "audited_runs": report["audited_runs"],
        "missing_runs": len(missing),
        "failed_runs": report["failed_runs"],
        "global_errors": len(global_errors),
        "partial_checks_pass": partial_checks_pass,
        "complete_matrix": complete_matrix,
        "pass": final_pass,
        "elapsed_sec": report["elapsed_sec"],
        "output": str(output),
    }, indent=2))
    if args.completed_only:
        return 0 if partial_checks_pass else 1
    return 0 if final_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
