#!/usr/bin/env python3
"""Fig7 Tier-2: AdaBN (zero-label) recovery of the cross-cell transfer gap.

The source model A carries BatchNorm running statistics calibrated to cell A's
input distribution. Applied zero-shot to cell B (Choice B: B's own input
scaler), those stats are miscalibrated -- a plausible large share of the
below-conservation transfer gap. AdaBN recalibrates ONLY the 9 BatchNorm1d
running_mean/var by forwarding cell B's TRAIN-chrom inputs (NO labels, NO weight
updates), then evaluates on B's held-out test folds. This decomposes the
transfer gap into (removable input-distribution shift) vs (residual genuine
mapping difference).

Reuses the exact Choice-B loading of fig7_transfer_matrix.py (build_datasets
already constructs B's train split at no extra cost). Produces an AdaBN 4x4
transfer matrix, 3-seed, and its delta over the no-adapt Choice-B matrix.

Writes results/deepis_direct/fig7_transfer/transfer_matrix_adabn.json.
"""
from __future__ import annotations

import os

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from scripts.deepis_direct.make_clean_outer_manifest import CELLS, FOLDS, SEEDS  # noqa: E402
from src.deepis_direct.data import DataConfig, build_datasets  # noqa: E402
from src.deepis_direct.model import DilatedISRegressor, ModelConfig  # noqa: E402
from src.deepis_direct.train import evaluate_split, _pearson  # noqa: E402

OUT = ROOT / "results/deepis_direct/fig7_transfer"
COARSE_HALF_KB = 700
BATCH = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_state(cell, fold, seed):
    return torch.load(
        ROOT / "results/deepis_direct" / f"CLEAN_OOF_F{fold}_{cell}_seed{seed}" / "best.pt",
        map_location="cpu", weights_only=False)


def fresh_model(ck):
    m = DilatedISRegressor(ModelConfig(**ck["model_config"]))
    m.load_state_dict(ck["model_state"])
    return m.to(DEVICE).eval()


def crop(x):
    full = x.shape[-1]
    keep = COARSE_HALF_KB * 2
    if keep < full:
        s = (full - keep) // 2
        return x[:, :, s:s + keep]
    return x


def adabn_recalibrate(model, train_x):
    """Zero-label: reset + recompute BN running stats on target train inputs
    (cumulative average -> exact target statistics). Weights untouched."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.reset_running_stats()
            m.momentum = None          # cumulative moving average
            m.train()                  # update running stats on forward
    # everything non-BN stays in eval (dropout off) via the loop below
    with torch.no_grad():
        n = train_x.shape[0]
        for i in range(0, n, BATCH):
            xb = torch.from_numpy(train_x[i:i + BATCH]).to(DEVICE)
            model(xb)
    model.eval()
    return model


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cells, seeds = list(CELLS), list(SEEDS)
    preds = {A: {B: {s: [] for s in seeds} for B in cells} for A in cells}
    yB = {B: [] for B in cells}
    t_start = time.time()

    for B in cells:
        for f in sorted(FOLDS):
            t0 = time.time()
            cfg = DataConfig(
                cells=(B,), variant="win1m", input_scaling="train_robust",
                input_source="h5_float32", input_scaler_max_values_per_channel=2_000_000,
                val_chroms=tuple(FOLDS[f]["val"]), test_chroms=tuple(FOLDS[f]["test"]))
            bundle = build_datasets(cfg)
            bundle.train.x = crop(bundle.train.x)
            bundle.test.x = crop(bundle.test.x)
            train_x = np.ascontiguousarray(bundle.train.x)
            yB[B].append(np.asarray(bundle.test.y_std, dtype=np.float64))
            for A in cells:
                for s in seeds:
                    ck = load_state(A, f, s)
                    model = fresh_model(ck)                 # A's weights + A's BN stats
                    model = adabn_recalibrate(model, train_x)  # -> B's BN stats
                    res = evaluate_split(model, bundle.test, bundle, DEVICE, BATCH)
                    preds[A][B][s].append(np.asarray(res["pred"], dtype=np.float64))
                    del model, ck
            torch.cuda.empty_cache()
            print(f"[{time.time()-t_start:7.0f}s] AdaBN target={B} fold{f} "
                  f"ntrain={len(train_x)} ntest={len(bundle.test.y_std)} "
                  f"in {time.time()-t0:.0f}s", flush=True)

    yB_pool = {B: np.concatenate(yB[B]) for B in cells}
    matrix = {A: {B: {} for B in cells} for A in cells}
    for A in cells:
        for B in cells:
            ps = {str(s): float(_pearson(np.concatenate(preds[A][B][s]), yB_pool[B]))
                  for s in seeds}
            v = np.array(list(ps.values()))
            matrix[A][B] = {"pearson_mean": float(v.mean()),
                            "pearson_std": float(v.std(ddof=0)), "per_seed": ps}

    # compare to no-adapt Choice-B matrix + conservation
    base = json.load(open(OUT / "transfer_matrix_choiceB.json"))
    Mb = base["matrix_rows_source_cols_target"]
    sim = json.load(open(OUT / "is_similarity.json"))
    diag = [matrix[c][c]["pearson_mean"] for c in cells]
    offd = [matrix[A][B]["pearson_mean"] for A in cells for B in cells if A != B]
    offd_base = [Mb[A][B]["pearson_mean"] for A in cells for B in cells if A != B]
    summary = {
        "design": "AdaBN (zero-label BN recalibration on target train), clean "
                  "5-fold OOF pooled, 3-seed",
        "cells": cells, "seeds": seeds,
        "matrix_rows_source_cols_target": matrix,
        "diagonal_mean": float(np.mean(diag)),
        "offdiagonal_mean_adabn": float(np.mean(offd)),
        "offdiagonal_mean_noadapt_choiceB": float(np.mean(offd_base)),
        "adabn_gain_offdiag": float(np.mean(offd) - np.mean(offd_base)),
        "conservation_offdiag_mean": sim["off_diag_mean"],
        "adabn_minus_conservation": float(np.mean(offd) - sim["off_diag_mean"]),
    }
    (OUT / "transfer_matrix_adabn.json").write_text(json.dumps(summary, indent=2))

    print("\n==== AdaBN transfer matrix (raw Pearson, 3-seed mean) ====")
    print(f"{'src\\\\tgt':<10}" + "".join(f"{c:>10}" for c in cells))
    for A in cells:
        print(f"{A:<10}" + "".join(f"{matrix[A][B]['pearson_mean']:>10.4f}" for B in cells))
    print(f"\ndiagonal mean                = {summary['diagonal_mean']:.4f}")
    print(f"off-diag AdaBN               = {summary['offdiagonal_mean_adabn']:.4f}")
    print(f"off-diag no-adapt (Choice B) = {summary['offdiagonal_mean_noadapt_choiceB']:.4f}")
    print(f"AdaBN gain over no-adapt     = {summary['adabn_gain_offdiag']:+.4f}")
    print(f"conservation baseline        = {summary['conservation_offdiag_mean']:.4f}")
    print(f"AdaBN - conservation         = {summary['adabn_minus_conservation']:+.4f} "
          f"({'still BELOW conservation' if summary['adabn_minus_conservation']<0 else 'AT/ABOVE conservation -> gap was mostly removable distribution shift'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
