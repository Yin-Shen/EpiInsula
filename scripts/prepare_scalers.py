#!/usr/bin/env python3
"""Precompute frozen fold/cell train-only input-scaler manifests."""
from __future__ import annotations

import argparse
import time


from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_cv_manifest import CELLS, FOLDS
from epiinsula.data import DataConfig, fit_input_standardizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=sorted(FOLDS))
    parser.add_argument("--cell", choices=CELLS)
    args = parser.parse_args()
    for fold, split in FOLDS.items():
        if args.fold is not None and fold != args.fold:
            continue
        for cell in CELLS:
            if args.cell is not None and cell != args.cell:
                continue
            config = DataConfig(
                cells=(cell,),
                variant="win1m",
                val_chroms=split["val"],
                test_chroms=split["test"],
                input_scaling="train_robust",
                input_source="h5_float32",
            )
            start = time.time()
            scaler = fit_input_standardizer(config)
            if scaler is None:
                raise RuntimeError("train_robust returned no scaler")
            provenance = scaler.provenance[cell]
            print(
                f"fold={fold} cell={cell} seconds={time.time()-start:.1f} "
                f"digest={scaler.as_dict()['sha256']} "
                f"manifest={provenance['input_scaler_manifest_path']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
