#!/usr/bin/env python3
"""Compare frozen clean CNN OOF predictions with same-fold shallow controls."""
from __future__ import annotations

import os

import csv
import json
from pathlib import Path

import numpy as np

from scripts.deepis_direct.analyze_clean_outer_oof import error_metrics, load_all
from scripts.deepis_direct.make_clean_baseline_manifest import OUT as BASELINE_MANIFEST
from scripts.deepis_direct.make_clean_outer_manifest import CELLS, FOLDS, SEEDS
from src.deepis_direct.genomic_resampling import (
    block_diagnostics,
    bootstrap_pearson,
    chromosome_stratified_draws,
    make_gap_aware_blocks,
)


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
RESULTS = ROOT / "results/deepis_direct"
MAIN_PREFLIGHT = RESULTS / "clean_outer_cv/clean_outer_artifact_preflight.json"
BASE_DIR = RESULTS / "clean_outer_baselines"
OUT_JSON = BASE_DIR / "clean_baseline_oof_analysis.json"
OUT_CSV = BASE_DIR / "clean_baseline_seedwise.csv"
OUT_CHROM_CSV = BASE_DIR / "clean_baseline_per_chrom.csv"
N_BOOT = 2_000
BLOCK_BINS = (50, 100, 200)
BASELINES = {
    "B0_constant": None,
    "B1_ridge_ctcf": "b1_ridge_ctcf_pred",
    "B2_ridge_all": "b2_ridge_all_pred",
    "B3_xgboost": "b3_xgboost_pred",
}


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def pearson_delta(deep: dict, baseline: dict) -> float | None:
    if not np.isfinite(baseline["pearson"]):
        return None
    return deep["pearson"] - baseline["pearson"]


def baseline_error_metrics(name: str, pred: np.ndarray, truth: np.ndarray) -> dict:
    if name == "B0_constant":
        residual = np.asarray(pred, np.float64) - np.asarray(truth, np.float64)
        return {
            "pearson": float("nan"),
            "spearman": float("nan"),
            "rmse": float(np.sqrt(np.mean(residual * residual))),
            "mae": float(np.mean(np.abs(residual))),
        }
    return error_metrics(pred, truth)


def require_ready() -> None:
    if not MAIN_PREFLIGHT.exists():
        raise FileNotFoundError("main clean OOF preflight is missing")
    main_gate = json.loads(MAIN_PREFLIGHT.read_text(encoding="utf-8"))
    if main_gate.get("pass") is not True or main_gate.get("complete_matrix") is not True:
        raise ValueError("main clean OOF preflight has not passed")
    with BASELINE_MANIFEST.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 20 or any(row["status"] != "done" for row in rows):
        raise ValueError("clean baseline matrix is incomplete")


def load_baseline_fold(cell: str, fold: int) -> dict:
    directory = BASE_DIR / f"fold{fold}"
    summary = json.loads((directory / f"{cell}.json").read_text(encoding="utf-8"))
    reproduction = json.loads(
        (directory / f"{cell}_reproduction_check.json").read_text(encoding="utf-8")
    )
    if reproduction.get("pass") is not True:
        raise ValueError(f"baseline reproduction failed: fold={fold} cell={cell}")
    with np.load(directory / f"{cell}_test_preds.npz") as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    with np.load(directory / f"{cell}_ridge_models.npz") as models:
        train_mean = float(models["b0_train_target_mean"])
    arrays["b0_constant_pred"] = np.full_like(arrays["y"], train_mean)
    arrays["summary"] = summary
    return arrays


def align_cell(main: dict, cell: str) -> dict:
    parts = {
        "truth": [], "chrom": [], "pos": [],
        "main_seed": {seed: [] for seed in SEEDS}, "main_ensemble": [],
        "baseline": {name: [] for name in BASELINES},
    }
    for fold in sorted(FOLDS):
        current = main[fold][cell]
        baseline = load_baseline_fold(cell, fold)
        main_keys = list(zip(current["chrom"].tolist(), current["pos"].tolist()))
        base_keys = list(zip(baseline["chrom"].tolist(), baseline["pos"].tolist()))
        if set(main_keys) != set(base_keys):
            raise ValueError(f"baseline/main coordinate mismatch: fold={fold} cell={cell}")
        index = {key: item for item, key in enumerate(base_keys)}
        order = np.asarray([index[key] for key in main_keys], dtype=np.int64)
        if not np.array_equal(baseline["y"][order], current["y_raw"].astype(np.float32)):
            raise ValueError(f"baseline/main target mismatch: fold={fold} cell={cell}")
        parts["truth"].append(current["y_raw"])
        parts["chrom"].append(current["chrom"])
        parts["pos"].append(current["pos"])
        for seed in SEEDS:
            parts["main_seed"][seed].append(current["runs"][seed]["pred_raw"])
        parts["main_ensemble"].append(current["ensemble_pred_raw"])
        for name, key in BASELINES.items():
            actual = "b0_constant_pred" if key is None else key
            parts["baseline"][name].append(baseline[actual][order].astype(np.float64))
    return {
        "truth": np.concatenate(parts["truth"]).astype(np.float64),
        "chrom": np.concatenate(parts["chrom"]),
        "pos": np.concatenate(parts["pos"]),
        "main_seed": {
            seed: np.concatenate(values) for seed, values in parts["main_seed"].items()
        },
        "main_ensemble": np.concatenate(parts["main_ensemble"]),
        "baseline": {
            name: np.concatenate(values) for name, values in parts["baseline"].items()
        },
    }


def rmse_draws(pred: np.ndarray, truth: np.ndarray, blocks, draws) -> np.ndarray:
    squared = (np.asarray(pred, np.float64) - np.asarray(truth, np.float64)) ** 2
    sums = np.asarray([squared[block.indices].sum() for block in blocks])
    counts = np.asarray([len(block.indices) for block in blocks])
    return np.sqrt(sums[draws].sum(axis=1) / counts[draws].sum(axis=1))


def analyze(main: dict) -> tuple[dict, list[dict], list[dict]]:
    report = {}
    seed_rows = []
    chrom_rows = []
    for cell in CELLS:
        arrays = align_cell(main, cell)
        truth = arrays["truth"]
        baseline_metrics = {
            name: baseline_error_metrics(name, pred, truth)
            for name, pred in arrays["baseline"].items()
        }
        seedwise = {}
        for seed in SEEDS:
            deep = error_metrics(arrays["main_seed"][seed], truth)
            comparisons = {
                name: {
                    "pearson_deep_minus_baseline": pearson_delta(deep, metrics),
                    "rmse_baseline_minus_deep": metrics["rmse"] - deep["rmse"],
                    "mae_baseline_minus_deep": metrics["mae"] - deep["mae"],
                }
                for name, metrics in baseline_metrics.items()
            }
            seedwise[str(seed)] = {"deep": deep, "comparisons": comparisons}
            for name, values in comparisons.items():
                seed_rows.append({"cell": cell, "seed": seed, "baseline": name, **values})
        ensemble = error_metrics(arrays["main_ensemble"], truth)
        ensemble_comparisons = {
            name: {
                "pearson_deep_minus_baseline": pearson_delta(ensemble, metrics),
                "rmse_baseline_minus_deep": metrics["rmse"] - ensemble["rmse"],
                "mae_baseline_minus_deep": metrics["mae"] - ensemble["mae"],
            }
            for name, metrics in baseline_metrics.items()
        }
        bootstrap = {}
        for block_bins in BLOCK_BINS:
            blocks = make_gap_aware_blocks(arrays["chrom"], arrays["pos"], block_bins)
            draws = chromosome_stratified_draws(blocks, N_BOOT, seed=30_000 + block_bins)
            deep_corr = bootstrap_pearson(arrays["main_ensemble"], truth, blocks, draws)
            deep_rmse = rmse_draws(arrays["main_ensemble"], truth, blocks, draws)
            conditions = {}
            for name, pred in arrays["baseline"].items():
                base_rmse = rmse_draws(pred, truth, blocks, draws)
                if name == "B0_constant":
                    corr_interval = None
                else:
                    base_corr = bootstrap_pearson(pred, truth, blocks, draws)
                    corr_interval = [
                        float(x) for x in np.percentile(deep_corr - base_corr, [2.5, 97.5])
                    ]
                conditions[name] = {
                    "pearson_deep_minus_baseline_ci95": corr_interval,
                    "rmse_baseline_minus_deep_ci95": [
                        float(x) for x in np.percentile(base_rmse - deep_rmse, [2.5, 97.5])
                    ],
                }
            bootstrap[str(block_bins)] = {
                "block_diagnostics": block_diagnostics(blocks),
                "ensemble_comparisons": conditions,
            }
        for chromosome in sorted(np.unique(arrays["chrom"])):
            mask = arrays["chrom"] == chromosome
            deep_chr = error_metrics(arrays["main_ensemble"][mask], truth[mask])
            for name, pred in arrays["baseline"].items():
                base_chr = baseline_error_metrics(name, pred[mask], truth[mask])
                chrom_rows.append({
                    "cell": cell,
                    "chromosome": f"chr{int(chromosome)+1}",
                    "baseline": name,
                    "n": int(mask.sum()),
                    "pearson_deep_minus_baseline": pearson_delta(deep_chr, base_chr),
                    "rmse_baseline_minus_deep": base_chr["rmse"] - deep_chr["rmse"],
                })
        report[cell] = {
            "n_oof": int(len(truth)),
            "baselines": baseline_metrics,
            "deep_seedwise": seedwise,
            "deep_ensemble": {"metrics": ensemble, "comparisons": ensemble_comparisons},
            "paired_gap_aware_bootstrap": bootstrap,
        }
    return report, seed_rows, chrom_rows


def main() -> int:
    require_ready()
    main_data = load_all()
    report, seed_rows, chrom_rows = analyze(main_data)
    output = {
        "design": "same-input/window/fold deterministic shallow controls versus clean CNN OOF",
        "primary_estimand": "seedwise CNN comparison; ensemble explicitly secondary",
        "cells": report,
        "guardrails": [
            "B0 correlation is undefined and stored as null; use its RMSE/MAE.",
            "XGBoost uses validation-best iteration_range, not all fitted trees.",
            "Paired intervals reuse identical genomic blocks within cell/condition.",
            "This task-specific comparison does not establish universal architecture superiority.",
        ],
    }
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(json_safe(output), indent=2, allow_nan=False), encoding="utf-8"
    )
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        fields = sorted(set().union(*(row.keys() for row in seed_rows)))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(seed_rows)
    with OUT_CHROM_CSV.open("w", newline="", encoding="utf-8") as handle:
        fields = sorted(set().union(*(row.keys() for row in chrom_rows)))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(chrom_rows)
    print(json.dumps({
        "deep_ensemble_pearson": {
            cell: report[cell]["deep_ensemble"]["metrics"]["pearson"] for cell in CELLS
        },
        "out": str(OUT_JSON),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
