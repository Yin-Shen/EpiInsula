#!/usr/bin/env python3
"""Aggregate the frozen clean full-autosome OOF prediction matrix.

This script is intentionally outcome-blind until all 60 expected runs exist. It
computes seedwise raw-IS metrics, separately labeled ensemble metrics, and the
oracle-referenced standardized deviation diagnostic with physical-coordinate,
gap-aware, chromosome-stratified joint resampling.
"""
from __future__ import annotations

import os

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_cv_manifest import CELLS, FOLDS, SEEDS
from epiinsula.resampling import (
    block_diagnostics,
    bootstrap_pearson,
    chromosome_stratified_draws,
    make_gap_aware_blocks,
)


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))
RESULTS = ROOT / "results"
OUT_DIR = RESULTS / "clean_outer_cv"
OUT_JSON = OUT_DIR / "clean_oof_analysis.json"
OUT_SEED_CSV = OUT_DIR / "clean_oof_seedwise.csv"
OUT_CHROM_CSV = OUT_DIR / "clean_oof_per_chrom.csv"
N_BOOT = 2_000
BLOCK_BINS = (50, 100, 200)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def error_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    residual = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    return {
        "pearson": pearson(pred, truth),
        "spearman": float(spearmanr(pred, truth).statistic),
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
    }


def partial_correlation(pred: np.ndarray, truth: np.ndarray, consensus: np.ndarray) -> float:
    design = np.column_stack([np.ones(len(consensus)), consensus])
    pred_residual = pred - design @ np.linalg.lstsq(design, pred, rcond=None)[0]
    truth_residual = truth - design @ np.linalg.lstsq(design, truth, rcond=None)[0]
    return pearson(pred_residual, truth_residual)


def incremental_r2(pred: np.ndarray, truth: np.ndarray, consensus: np.ndarray) -> float:
    model_sse = float(np.sum((pred - truth) ** 2))
    consensus_sse = float(np.sum((consensus - truth) ** 2))
    return 1.0 - model_sse / consensus_sse


def load_run(cell: str, fold: int, seed: int) -> dict:
    split = FOLDS[fold]
    run = RESULTS / f"OOF_F{fold}_{cell}_seed{seed}"
    required = [run / name for name in ("summary.json", "best.pt", "history.json", "test_predictions.npz")]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"incomplete clean OOF run {run}: {missing}")
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    dc = summary["data_config"]
    if dc.get("input_scaling") != "train_robust" or dc.get("input_source") != "h5_float32":
        raise ValueError(f"non-clean input mode in {run}: {dc}")
    if dc.get("val_chroms") != list(split["val"]) or dc.get("test_chroms") != list(split["test"]):
        raise ValueError(f"split mismatch in {run}")
    if not summary.get("input_standardizer") or not summary.get("run_provenance"):
        raise ValueError(f"missing clean provenance in {run}")
    standardizer = summary["y_standardizer"]
    mean = float(standardizer["mean"][cell])
    std = float(standardizer["std"][cell])
    with np.load(run / "test_predictions.npz") as data:
        output = {name: data[name].copy() for name in data.files}
    if set(np.unique(output["chrom"]).tolist()) != set(split["test"]):
        raise ValueError(f"prediction chromosomes mismatch in {run}")
    keys = list(zip(output["chrom"].tolist(), output["pos"].tolist()))
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate prediction loci in {run}")
    for name, values in output.items():
        if values.dtype.kind in "fc" and not np.isfinite(values).all():
            raise ValueError(f"non-finite {name} in {run}")
    output["pred_raw"] = output["pred_std"].astype(np.float64) * std + mean
    output["summary"] = summary
    output["run_dir"] = str(run.relative_to(ROOT))
    return output


def align_seed_runs(runs: dict[int, dict]) -> dict:
    anchor = runs[SEEDS[0]]
    anchor_keys = list(zip(anchor["chrom"].tolist(), anchor["pos"].tolist()))
    aligned = {}
    for seed, run in runs.items():
        keys = list(zip(run["chrom"].tolist(), run["pos"].tolist()))
        if set(keys) != set(anchor_keys):
            raise ValueError(f"seed coordinate mismatch: seed={seed}")
        index = {key: item for item, key in enumerate(keys)}
        order = np.asarray([index[key] for key in anchor_keys], dtype=np.int64)
        for target in ("y_std", "y_raw", "chrom", "pos", "cell"):
            if not np.array_equal(run[target][order], anchor[target]):
                raise ValueError(f"seed {seed} target/index mismatch for {target}")
        aligned[seed] = {
            **run,
            "pred_std": run["pred_std"][order].astype(np.float64),
            "pred_raw": run["pred_raw"][order].astype(np.float64),
        }
    return {
        "chrom": anchor["chrom"].astype(np.int16),
        "pos": anchor["pos"].astype(np.int64),
        "y_std": anchor["y_std"].astype(np.float64),
        "y_raw": anchor["y_raw"].astype(np.float64),
        "runs": aligned,
        "ensemble_pred_std": np.mean([aligned[seed]["pred_std"] for seed in SEEDS], axis=0),
        "ensemble_pred_raw": np.mean([aligned[seed]["pred_raw"] for seed in SEEDS], axis=0),
    }


def load_all() -> dict:
    output = {}
    for fold in sorted(FOLDS):
        output[fold] = {}
        for cell in CELLS:
            runs = {seed: load_run(cell, fold, seed) for seed in SEEDS}
            output[fold][cell] = align_seed_runs(runs)
    return output


def oof_raw_metrics(data: dict) -> tuple[dict, list[dict], list[dict]]:
    report = {}
    seed_rows = []
    chrom_rows = []
    for cell in CELLS:
        cell_report = {"seedwise": {}, "ensemble": {}}
        for seed in SEEDS:
            pred = np.concatenate([data[fold][cell]["runs"][seed]["pred_raw"] for fold in sorted(FOLDS)])
            truth = np.concatenate([data[fold][cell]["y_raw"] for fold in sorted(FOLDS)])
            metrics = error_metrics(pred, truth)
            cell_report["seedwise"][str(seed)] = metrics
            seed_rows.append({"analysis": "raw_is", "cell": cell, "seed": seed, **metrics})
        pred_ensemble = np.concatenate([data[fold][cell]["ensemble_pred_raw"] for fold in sorted(FOLDS)])
        truth = np.concatenate([data[fold][cell]["y_raw"] for fold in sorted(FOLDS)])
        cell_report["ensemble"] = error_metrics(pred_ensemble, truth)

        for fold in sorted(FOLDS):
            current = data[fold][cell]
            for seed_label, pred in [
                *[(str(seed), current["runs"][seed]["pred_raw"]) for seed in SEEDS],
                ("ensemble", current["ensemble_pred_raw"]),
            ]:
                for chromosome in sorted(np.unique(current["chrom"])):
                    mask = current["chrom"] == chromosome
                    chrom_rows.append({
                        "analysis": "raw_is",
                        "cell": cell,
                        "fold": fold,
                        "seed": seed_label,
                        "chromosome": f"chr{int(chromosome) + 1}",
                        "n": int(mask.sum()),
                        **error_metrics(pred[mask], current["y_raw"][mask]),
                    })
        report[cell] = cell_report
    return report, seed_rows, chrom_rows


def align_cells_in_fold(data: dict, fold: int) -> dict:
    key_sets = {
        cell: set(zip(data[fold][cell]["chrom"].tolist(), data[fold][cell]["pos"].tolist()))
        for cell in CELLS
    }
    common = set.intersection(*key_sets.values())
    order = sorted((int(chrom), int(pos)) for chrom, pos in common)
    aligned = {"chrom": np.array([key[0] for key in order], dtype=np.int16),
               "pos": np.array([key[1] for key in order], dtype=np.int64)}
    for cell in CELLS:
        current = data[fold][cell]
        index = {(int(chrom), int(pos)): item for item, (chrom, pos) in enumerate(
            zip(current["chrom"], current["pos"]))}
        selection = np.asarray([index[key] for key in order], dtype=np.int64)
        aligned[cell] = {
            "truth": current["y_std"][selection],
            "seed_pred": {seed: current["runs"][seed]["pred_std"][selection] for seed in SEEDS},
            "ensemble_pred": current["ensemble_pred_std"][selection],
        }
    return aligned


def deviation_metrics(pred: np.ndarray, truth: np.ndarray, consensus: np.ndarray) -> dict:
    true_dev = truth - consensus
    pred_dev = pred - consensus
    slope = float(np.polyfit(true_dev, pred_dev, 1)[0])
    return {
        "dev_pearson": pearson(pred_dev, true_dev),
        "pred_vs_dev_pearson": pearson(pred, true_dev),
        "partial_pearson_controlling_consensus": partial_correlation(pred, truth, consensus),
        "incremental_r2_vs_consensus": incremental_r2(pred, truth, consensus),
        "dev_rmse": float(np.sqrt(np.mean((pred_dev - true_dev) ** 2))),
        "dev_mae": float(np.mean(np.abs(pred_dev - true_dev))),
        "dev_calibration_slope": slope,
        "shared_term_zero_prediction_null": pearson(-consensus, true_dev),
    }


def deviation_analysis(data: dict) -> tuple[dict, list[dict], list[dict], dict]:
    folds = {fold: align_cells_in_fold(data, fold) for fold in sorted(FOLDS)}
    report = {"per_fold": {}, "combined": {}}
    seed_rows = []
    chrom_rows = []
    combined_arrays = {cell: {"truth": [], "consensus": [], "chrom": [], "pos": [],
                              "seed_pred": {seed: [] for seed in SEEDS}, "ensemble_pred": []}
                       for cell in CELLS}
    for fold, aligned in folds.items():
        report["per_fold"][str(fold)] = {}
        for cell in CELLS:
            consensus = np.mean([aligned[other]["truth"] for other in CELLS if other != cell], axis=0)
            cell_fold = {"n_common": int(len(consensus)), "seedwise": {}, "ensemble": {}}
            for seed in SEEDS:
                metrics = deviation_metrics(aligned[cell]["seed_pred"][seed], aligned[cell]["truth"], consensus)
                cell_fold["seedwise"][str(seed)] = metrics
                seed_rows.append({"analysis": "deviation", "fold": fold, "cell": cell,
                                  "seed": seed, **metrics})
                combined_arrays[cell]["seed_pred"][seed].append(aligned[cell]["seed_pred"][seed])
            cell_fold["ensemble"] = deviation_metrics(
                aligned[cell]["ensemble_pred"], aligned[cell]["truth"], consensus
            )
            for seed_label, pred in [
                *[(str(seed), aligned[cell]["seed_pred"][seed]) for seed in SEEDS],
                ("ensemble", aligned[cell]["ensemble_pred"]),
            ]:
                for chromosome in sorted(np.unique(aligned["chrom"])):
                    mask = aligned["chrom"] == chromosome
                    chrom_rows.append({
                        "analysis": "deviation",
                        "cell": cell,
                        "fold": fold,
                        "seed": seed_label,
                        "chromosome": f"chr{int(chromosome) + 1}",
                        "n": int(mask.sum()),
                        **deviation_metrics(
                            pred[mask], aligned[cell]["truth"][mask], consensus[mask]
                        ),
                    })
            report["per_fold"][str(fold)][cell] = cell_fold
            combined_arrays[cell]["truth"].append(aligned[cell]["truth"])
            combined_arrays[cell]["consensus"].append(consensus)
            combined_arrays[cell]["chrom"].append(aligned["chrom"])
            combined_arrays[cell]["pos"].append(aligned["pos"])
            combined_arrays[cell]["ensemble_pred"].append(aligned[cell]["ensemble_pred"])

    for cell in CELLS:
        arrays = combined_arrays[cell]
        truth = np.concatenate(arrays["truth"])
        consensus = np.concatenate(arrays["consensus"])
        ensemble = np.concatenate(arrays["ensemble_pred"])
        combined = {"n_common_oof": int(len(truth)), "seedwise": {},
                    "ensemble": deviation_metrics(ensemble, truth, consensus)}
        for seed in SEEDS:
            pred = np.concatenate(arrays["seed_pred"][seed])
            metrics = deviation_metrics(pred, truth, consensus)
            combined["seedwise"][str(seed)] = metrics
        report["combined"][cell] = combined
        arrays["truth"] = truth
        arrays["consensus"] = consensus
        arrays["chrom"] = np.concatenate(arrays["chrom"])
        arrays["pos"] = np.concatenate(arrays["pos"])
        arrays["ensemble_pred"] = ensemble
        arrays["seed_pred"] = {seed: np.concatenate(parts) for seed, parts in arrays["seed_pred"].items()}
    return report, seed_rows, chrom_rows, combined_arrays


def bootstrap_deviation(combined: dict) -> dict:
    # Cell intersections/fold alignments produce identical common OOF coordinates.
    anchor = combined[CELLS[0]]
    for cell in CELLS[1:]:
        if not np.array_equal(combined[cell]["chrom"], anchor["chrom"]) or not np.array_equal(
            combined[cell]["pos"], anchor["pos"]
        ):
            raise ValueError("combined cross-cell OOF coordinates are not identical")
    output = {}
    for block_bins in BLOCK_BINS:
        blocks = make_gap_aware_blocks(anchor["chrom"], anchor["pos"], block_bins=block_bins)
        draws = chromosome_stratified_draws(blocks, N_BOOT, seed=10_000 + block_bins)
        per_cell_draws = []
        per_cell_r2 = []
        block_r2 = {}
        block_members = [block.indices for block in blocks]
        for cell in CELLS:
            arrays = combined[cell]
            truth = arrays["truth"]
            consensus = arrays["consensus"]
            pred = arrays["ensemble_pred"]
            corr_draws = bootstrap_pearson(pred - consensus, truth - consensus, blocks, draws)
            per_cell_draws.append(corr_draws)
            model_sq = (pred - truth) ** 2
            consensus_sq = (consensus - truth) ** 2
            model_block = np.array([model_sq[index].sum() for index in block_members])
            consensus_block = np.array([consensus_sq[index].sum() for index in block_members])
            r2_draws = 1.0 - model_block[draws].sum(axis=1) / consensus_block[draws].sum(axis=1)
            per_cell_r2.append(r2_draws)
            block_r2[cell] = r2_draws
        mean_corr = np.mean(np.vstack(per_cell_draws), axis=0)
        mean_r2 = np.mean(np.vstack(per_cell_r2), axis=0)
        output[str(block_bins)] = {
            "block_diagnostics": block_diagnostics(blocks),
            "cells": {
                cell: {
                    "dev_pearson_ci95": [float(x) for x in np.percentile(per_cell_draws[i], [2.5, 97.5])],
                    "incremental_r2_ci95": [float(x) for x in np.percentile(block_r2[cell], [2.5, 97.5])],
                }
                for i, cell in enumerate(CELLS)
            },
            "mean_across_fixed_cells": {
                "dev_pearson_ci95": [float(x) for x in np.percentile(mean_corr, [2.5, 97.5])],
                "incremental_r2_ci95": [float(x) for x in np.percentile(mean_r2, [2.5, 97.5])],
            },
        }
    return output


def apply_kill_rule(deviation: dict, bootstrap: dict) -> dict:
    point = {
        cell: deviation["combined"][cell]["ensemble"]["incremental_r2_vs_consensus"]
        for cell in CELLS
    }
    conservative = bootstrap[str(max(BLOCK_BINS))]
    lower = {
        cell: conservative["cells"][cell]["incremental_r2_ci95"][0]
        for cell in CELLS
    }
    aggregate_lower = conservative["mean_across_fixed_cells"]["incremental_r2_ci95"][0]
    passed = (
        all(value > 0 for value in point.values())
        and sum(value > 0 for value in lower.values()) >= 3
        and aggregate_lower > 0
    )
    return {
        "predeclared_rule": (
            "pass deviation mainline iff ensemble incremental R2 is positive in all four cells, "
            "the 200-bin gap-aware lower CI is positive in at least three cells, and the fixed-panel "
            "mean lower CI is positive"
        ),
        "point_incremental_r2": point,
        "lower_ci_200bin": lower,
        "fixed_panel_mean_lower_ci_200bin": aggregate_lower,
        "pass_deviation_mainline": bool(passed),
        "fallback_if_fail": "narrow epigenome-to-insulation predictor benchmark",
    }


def main() -> int:
    data = load_all()
    raw, seed_rows_raw, chrom_rows = oof_raw_metrics(data)
    deviation, seed_rows_dev, chrom_rows_dev, combined = deviation_analysis(data)
    bootstrap = bootstrap_deviation(combined)
    kill_rule = apply_kill_rule(deviation, bootstrap)
    output = {
        "design": "frozen 5-fold x 4-cell x 3-seed retrospective clean full-autosome OOF",
        "input_mode": "train_robust on h5_float32; fold-train chromosomes only",
        "primary_estimand": "seedwise performance; ensemble explicitly secondary",
        "raw_is": raw,
        "standardized_oracle_referenced_deviation": deviation,
        "ensemble_gap_aware_bootstrap": bootstrap,
        "story_kill_rule": kill_rule,
        "guardrails": [
            "The model recipe was developed on this project before the clean OOF freeze; this is retrospective internal validation, not prospective blind validation.",
            "The deviation consensus uses other-cell true OOF insulation and is an evaluation oracle unless a direct residual model is trained.",
            "Bootstrap intervals condition on the three-model ensemble and fixed four-cell panel; seedwise results are reported separately.",
            "No causal or population-of-cell-types conclusion follows from these metrics.",
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(output, indent=2), encoding="utf-8")
    seed_rows = seed_rows_raw + seed_rows_dev
    with OUT_SEED_CSV.open("w", newline="", encoding="utf-8") as handle:
        fields = sorted(set().union(*(row.keys() for row in seed_rows)))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(seed_rows)
    with OUT_CHROM_CSV.open("w", newline="", encoding="utf-8") as handle:
        all_chrom_rows = chrom_rows + chrom_rows_dev
        fields = sorted(set().union(*(row.keys() for row in all_chrom_rows)))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_chrom_rows)
    print(json.dumps({
        "raw_ensemble_pearson": {cell: raw[cell]["ensemble"]["pearson"] for cell in CELLS},
        "deviation_incremental_r2": kill_rule["point_incremental_r2"],
        "pass_deviation_mainline": kill_rule["pass_deviation_mainline"],
        "out": str(OUT_JSON),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
