"""Test which input tracks carry cell-specific insulation deviations.

The existing channel-ablation table measures absolute within-cell Pearson and
cannot by itself localize the cell-specific part of the signal.  This analysis
reuses the same trained ablations but scores each model on deviation from the
leave-one-cell-out cross-cell consensus, on the canonical chr10/16/20 split.
"""
from __future__ import annotations

import os

import csv
import json
from pathlib import Path

import numpy as np

from analyze_cell_specificity import BLOCK, N_BOOT, _block_pairs, _pearson


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))
RUNS = ROOT / "results/deepis_direct"
OUT_JSON = RUNS / "revision/channel_ablation_deviation.json"
OUT_CSV = RUNS / "revision/tidy/channel_ablation_deviation.csv"
CELLS = ("h1hesc", "gm12878", "imr90", "k562")
SEEDS = (42, 13, 99)
CONDITIONS = {
    "full": "FINAL",
    "drop_CTCF": "ABL_CTCFout",
    "drop_RAD21": "ABL_RAD21out",
    "drop_ATAC": "ABL_ATACout",
    "drop_histones": "ABL_histonesout",
}


def load_ensemble(tag: str, cell: str) -> dict[str, np.ndarray]:
    runs = []
    for seed in SEEDS:
        path = RUNS / f"{tag}_{cell}_seed{seed}" / "test_predictions.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path) as data:
            runs.append({name: data[name].copy() for name in ("chrom", "pos", "pred_std", "y_std")})
    anchor = runs[0]
    keys = {(int(chrom), int(pos)): index for index, (chrom, pos) in enumerate(zip(anchor["chrom"], anchor["pos"]))}
    predictions = [anchor["pred_std"].astype(np.float64)]
    for run in runs[1:]:
        aligned = np.empty_like(predictions[0])
        for chrom, pos, value in zip(run["chrom"], run["pos"], run["pred_std"]):
            aligned[keys[(int(chrom), int(pos))]] = value
        predictions.append(aligned)
    return {
        "chrom": anchor["chrom"].astype(np.int64),
        "pos": anchor["pos"].astype(np.int64),
        "pred": np.mean(predictions, axis=0),
        "y": anchor["y_std"].astype(np.float64),
    }


def align(data: dict[str, np.ndarray], order: list[tuple[int, int]]) -> tuple[np.ndarray, ...]:
    index = {(int(chrom), int(pos)): item for item, (chrom, pos) in enumerate(zip(data["chrom"], data["pos"]))}
    selection = np.array([index[key] for key in order])
    return data["chrom"][selection], data["pred"][selection], data["y"][selection]


def bootstrap_correlations(x: np.ndarray, y: np.ndarray, blocks: list[np.ndarray],
                           choices: np.ndarray) -> np.ndarray:
    statistics = np.asarray([
        (
            len(index),
            float(np.sum(x[index])),
            float(np.sum(y[index])),
            float(np.sum(x[index] * x[index])),
            float(np.sum(y[index] * y[index])),
            float(np.sum(x[index] * y[index])),
        )
        for index in blocks
    ])
    sampled = statistics[choices].sum(axis=1)
    n, sum_x, sum_y, sum_xx, sum_yy, sum_xy = sampled.T
    covariance = sum_xy - sum_x * sum_y / n
    variance_x = sum_xx - sum_x * sum_x / n
    variance_y = sum_yy - sum_y * sum_y / n
    denominator = np.sqrt(np.maximum(variance_x * variance_y, 0))
    return np.divide(covariance, denominator, out=np.full_like(covariance, np.nan), where=denominator > 0)


def main() -> int:
    loaded = {
        condition: {cell: load_ensemble(tag, cell) for cell in CELLS}
        for condition, tag in CONDITIONS.items()
    }
    full = loaded["full"]
    common = set.intersection(*[
        set(zip(full[cell]["chrom"].tolist(), full[cell]["pos"].tolist()))
        for cell in CELLS
    ])
    order = sorted((int(chrom), int(pos)) for chrom, pos in common)

    truth = {}
    chrom_by_cell = {}
    prediction = {condition: {} for condition in CONDITIONS}
    for cell in CELLS:
        chrom, _, y = align(full[cell], order)
        truth[cell] = y
        chrom_by_cell[cell] = chrom
        for condition in CONDITIONS:
            current_chrom, pred, current_y = align(loaded[condition][cell], order)
            if not np.array_equal(current_chrom, chrom) or not np.allclose(current_y, y, rtol=0, atol=1e-7):
                raise ValueError(f"coordinate or target mismatch: {condition} {cell}")
            prediction[condition][cell] = pred

    consensus = {
        cell: np.mean([truth[other] for other in CELLS if other != cell], axis=0)
        for cell in CELLS
    }
    true_deviation = {cell: truth[cell] - consensus[cell] for cell in CELLS}

    rows = []
    report_cells = {}
    bootstrap_delta = {condition: [] for condition in CONDITIONS if condition != "full"}
    for cell_index, cell in enumerate(CELLS):
        chrom = chrom_by_cell[cell]
        target = true_deviation[cell]
        predicted_deviation = {
            condition: prediction[condition][cell] - consensus[cell]
            for condition in CONDITIONS
        }
        full_skill = _pearson(predicted_deviation["full"], target)
        blocks = _block_pairs(chrom)
        rng = np.random.default_rng(100 + cell_index)
        choices = rng.integers(0, len(blocks), size=(N_BOOT, len(blocks)))
        full_draws = bootstrap_correlations(predicted_deviation["full"], target, blocks, choices)
        condition_result = {}
        for condition in CONDITIONS:
            skill = _pearson(predicted_deviation[condition], target)
            delta = skill - full_skill
            skill_distribution = bootstrap_correlations(
                predicted_deviation[condition], target, blocks, choices
            )
            finite = np.isfinite(skill_distribution) & np.isfinite(full_draws)
            skill_distribution = skill_distribution[finite]
            delta_distribution = skill_distribution - full_draws[finite]
            result = {
                "dev_skill": skill,
                "dev_skill_ci95": [
                    float(np.percentile(skill_distribution, 2.5)),
                    float(np.percentile(skill_distribution, 97.5)),
                ],
                "delta_vs_full": delta,
                "delta_ci95": [
                    float(np.percentile(delta_distribution, 2.5)),
                    float(np.percentile(delta_distribution, 97.5)),
                ],
                "p_delta_ge_zero": float(np.mean(delta_distribution >= 0)),
            }
            condition_result[condition] = result
            if condition != "full":
                bootstrap_delta[condition].append(delta_distribution)
            rows.append({
                "cell": cell,
                "condition": condition,
                "dev_skill": skill,
                "ci_lo": result["dev_skill_ci95"][0],
                "ci_hi": result["dev_skill_ci95"][1],
                "delta_vs_full": delta,
                "delta_ci_lo": result["delta_ci95"][0],
                "delta_ci_hi": result["delta_ci95"][1],
            })
        report_cells[cell] = condition_result

    aggregate = {}
    for condition in CONDITIONS:
        skills = [report_cells[cell][condition]["dev_skill"] for cell in CELLS]
        item = {"mean_dev_skill_across_cells": float(np.mean(skills))}
        if condition != "full":
            draws = np.mean(np.vstack(bootstrap_delta[condition]), axis=0)
            deltas = [report_cells[cell][condition]["delta_vs_full"] for cell in CELLS]
            item.update({
                "mean_delta_vs_full": float(np.mean(deltas)),
                "mean_delta_ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                "p_mean_delta_ge_zero": float(np.mean(draws >= 0)),
            })
        aggregate[condition] = item

    report = {
        "question": "Which tracks carry prediction of cell-specific IS deviation from the cross-cell consensus?",
        "split": {"validation": "chr8", "test": ["chr10", "chr16", "chr20"]},
        "scale": "per-cell train-standardized IS",
        "n_common_loci": len(order),
        "seeds": list(SEEDS),
        "bootstrap": f"{N_BOOT} chromosome-respecting resamples of contiguous {BLOCK}-bin blocks",
        "definition": "delta = ablated deviation skill - full-model deviation skill; negative means the dropped channel carried cell-specific predictive signal",
        "cells": report_cells,
        "aggregate": aggregate,
        "guardrail": (
            "Retraining ablations measure unique predictive information conditional on the retained tracks. "
            "They do not establish a causal molecular mechanism."
        ),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"n common loci: {len(order)}")
    for condition, item in aggregate.items():
        if condition == "full":
            print(f"{condition:14s} mean deviation skill={item['mean_dev_skill_across_cells']:.4f}")
        else:
            print(f"{condition:14s} mean deviation skill={item['mean_dev_skill_across_cells']:.4f} "
                  f"delta={item['mean_delta_vs_full']:+.4f} "
                  f"CI=[{item['mean_delta_ci95'][0]:+.4f},{item['mean_delta_ci95'][1]:+.4f}] "
                  f"p>=0={item['p_mean_delta_ge_zero']:.4f}")
    print(f"json: {OUT_JSON}")
    print(f"csv: {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
