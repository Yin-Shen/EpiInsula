#!/usr/bin/env python3
"""Aggregate the frozen clean full-autosome OOF prediction matrix.

This script is intentionally outcome-blind until all 60 expected runs exist. It
computes seedwise raw-insulation metrics, a separately labeled ensemble summary,
and per-chromosome diagnostics.
"""
from __future__ import annotations

import argparse
import os

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


import sys

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_cv_manifest import CELLS, FOLDS, SEEDS, expected_status
from run_crossval import FREEZE, verify_freeze

RESULTS = ROOT / "results"
OUT_DIR = RESULTS / "clean_outer_cv"
OUT_JSON = OUT_DIR / "clean_oof_analysis.json"
OUT_SEED_CSV = OUT_DIR / "clean_oof_seedwise.csv"
OUT_CHROM_CSV = OUT_DIR / "clean_oof_per_chrom.csv"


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


def load_run(cell: str, fold: int, seed: int) -> dict:
    split = FOLDS[fold]
    run = RESULTS / f"OOF_F{fold}_{cell}_seed{seed}"
    required = [run / name for name in ("summary.json", "best.pt", "history.json", "test_predictions.npz")]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"incomplete clean OOF run {run}: {missing}")
    if expected_status(run, split, fold=fold, cell=cell, seed=seed) != "done":
        raise ValueError(f"run does not satisfy the frozen recipe/artifact contract: {run}")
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    freeze_digest = verify_freeze(FREEZE)
    os.environ["EPIINSULA_FREEZE_SHA256"] = freeze_digest
    data = load_all()
    raw, seed_rows, chrom_rows = oof_raw_metrics(data)
    output = {
        "design": "frozen 5-fold x 4-cell x 3-seed retrospective clean full-autosome OOF",
        "input_mode": "train_robust on h5_float32; fold-train chromosomes only",
        "primary_estimand": "seedwise performance; ensemble explicitly secondary",
        "raw_is": raw,
        "guardrails": [
            "The model recipe was developed on this project before the clean OOF freeze; this is retrospective internal validation, not prospective blind validation.",
            "Seedwise results are primary; the three-model ensemble is reported separately.",
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(output, indent=2), encoding="utf-8")
    with OUT_SEED_CSV.open("w", newline="", encoding="utf-8") as handle:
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
        "raw_ensemble_pearson": {cell: raw[cell]["ensemble"]["pearson"] for cell in CELLS},
        "out": str(OUT_JSON),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
