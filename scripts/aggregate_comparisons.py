#!/usr/bin/env python3
"""Validate and aggregate learned comparison arms over all held-out folds."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_cv_manifest import CELLS, FOLDS, SEEDS  # noqa: E402
from run_comparisons import (  # noqa: E402
    PROTOCOL,
    REQUESTED_BACKBONES,
    completed_status,
    run_dir,
)
from run_crossval import FREEZE, verify_freeze  # noqa: E402


def _pearson(pred: np.ndarray, truth: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if pred.size < 3 or pred.std() == 0 or truth.std() == 0:
        return float("nan")
    return float(np.corrcoef(pred, truth)[0, 1])


def _seed_tag(seeds: tuple[int, ...]) -> str:
    return "-".join(str(seed) for seed in seeds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backbones", nargs="+", choices=sorted(REQUESTED_BACKBONES),
        default=list(REQUESTED_BACKBONES),
    )
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--freeze-manifest", type=Path, default=FREEZE)
    args = parser.parse_args(argv)
    backbones = tuple(dict.fromkeys(args.backbones))
    seeds = tuple(sorted(set(args.seeds)))

    freeze_path = (
        args.freeze_manifest
        if args.freeze_manifest.is_absolute()
        else ROOT / args.freeze_manifest
    )
    freeze_digest = verify_freeze(freeze_path)
    os.environ["EPIINSULA_FREEZE_SHA256"] = freeze_digest
    os.environ["EPIINSULA_REQUIRE_FROZEN_SCALERS"] = "1"

    failures = []
    for backbone in backbones:
        for seed in seeds:
            for fold in FOLDS:
                for cell in CELLS:
                    valid, reason = completed_status(
                        backbone, fold, cell, seed, freeze_digest
                    )
                    if not valid:
                        failures.append(
                            f"{backbone}/seed{seed}/F{fold}/{cell}: {reason}"
                        )
    if failures:
        raise RuntimeError(
            f"cannot aggregate: {len(failures)} outputs are missing or invalid; "
            f"first: {failures[0]}"
        )

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "design": "five-fold held-out-chromosome OOF aggregation",
        "freeze_manifest_sha256": freeze_digest,
        "protocol": PROTOCOL,
        "seeds": list(seeds),
        "backbones": {},
    }
    for backbone in backbones:
        report["backbones"][backbone] = {}
        for cell in CELLS:
            per_seed = {}
            for seed in seeds:
                predictions, targets = [], []
                per_fold = {}
                for fold in FOLDS:
                    directory = run_dir(backbone, fold, cell, seed)
                    with np.load(
                        directory / "test_predictions.npz", allow_pickle=False
                    ) as archive:
                        pred = np.asarray(archive["pred_std"], dtype=np.float64)
                        truth = np.asarray(archive["y_std"], dtype=np.float64)
                    predictions.append(pred)
                    targets.append(truth)
                    per_fold[f"F{fold}"] = _pearson(pred, truth)
                per_seed[str(seed)] = {
                    "oof_pooled_pearson": _pearson(
                        np.concatenate(predictions), np.concatenate(targets)
                    ),
                    "per_fold_pearson": per_fold,
                }
            values = np.asarray(
                [per_seed[str(seed)]["oof_pooled_pearson"] for seed in seeds],
                dtype=np.float64,
            )
            report["backbones"][backbone][cell] = {
                "pearson_mean": float(values.mean()),
                "pearson_std": float(values.std(ddof=0)),
                "per_seed": per_seed,
            }

    verify_freeze(freeze_path)
    out_dir = ROOT / "results/comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"learned_comparison_summary_seeds{_seed_tag(seeds)}.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(output.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
