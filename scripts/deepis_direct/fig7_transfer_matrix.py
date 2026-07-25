#!/usr/bin/env python3
"""Fig7 Tier-1: clean pairwise single-cell -> single-cell transfer matrix.

Computes, for the current canonical DeepIS-Direct clean 5-fold OOF model, the
4x4 cross-cell transfer matrix by INFERENCE ONLY (no retraining, no M0, no
LOGO): the weights trained on source cell A (its fold-f checkpoint) are run on
target cell B's fold-f held-out test data; predictions are pooled across the 5
folds (which tile all 22 autosomes exactly once) into a genome-wide OOF Pearson,
averaged over seeds {42,13,99}.

NORMALIZATION = Choice B (harmonized): target B's inputs are scaled by B's OWN
train-fit RobustScaler (build_datasets default). This is the most charitable,
label-free setting; the A=B diagonal therefore reproduces the within-cell OOF
numbers in clean_outer_cv/clean_oof_seedwise.csv (a built-in correctness gate).

Metric is Pearson ONLY (the source model emits predictions in A's per-cell
z-space; Pearson is affine-invariant so cross-cell offset is irrelevant, but
R^2/MSE/MAE would be corrupted and are deliberately not reported).

Also computes the MODEL-FREE ground-truth insulation-score similarity
corr(y_B_A, y_B_B) between every cell pair on the identical OOF bins -- the
biological upper bound / conservation baseline that the adversarial review
flagged as the key self-consistency anchor.

Writes results/deepis_direct/fig7_transfer/{transfer_matrix_choiceB.json,
is_similarity.json}. Touches no existing artifact.
"""
from __future__ import annotations

import os

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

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


def ckpt_path(cell: str, fold: int, seed: int) -> Path:
    return ROOT / "results/deepis_direct" / f"CLEAN_OOF_F{fold}_{cell}_seed{seed}" / "best.pt"


def load_model(cell: str, fold: int, seed: int) -> DilatedISRegressor:
    ck = torch.load(ckpt_path(cell, fold, seed), map_location="cpu", weights_only=False)
    model = DilatedISRegressor(ModelConfig(**ck["model_config"]))
    model.load_state_dict(ck["model_state"])
    return model.to(DEVICE).eval()


def build_target_fold(cell: str, fold: int):
    """B's fold-f test split, cropped to +/-700 kb (identical to train.py)."""
    cfg = DataConfig(
        cells=(cell,),
        variant="win1m",
        input_scaling="train_robust",
        input_source="h5_float32",
        input_scaler_max_values_per_channel=2_000_000,
        val_chroms=tuple(FOLDS[fold]["val"]),
        test_chroms=tuple(FOLDS[fold]["test"]),
    )
    bundle = build_datasets(cfg)
    full = bundle.train.x.shape[-1]
    keep = COARSE_HALF_KB * 2
    if keep < full:
        start = (full - keep) // 2
        bundle.test.x = bundle.test.x[:, :, start:start + keep]
    return bundle


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cells = list(CELLS)
    seeds = list(SEEDS)

    # Accumulators. preds[A][B][seed] = list of per-fold pred arrays.
    preds = {A: {B: {s: [] for s in seeds} for B in cells} for A in cells}
    # target y and position key, pooled per B in fold order (model-free).
    tgt_y = {B: [] for B in cells}
    tgt_key = {B: [] for B in cells}

    t_start = time.time()
    for B in cells:
        for f in sorted(FOLDS):
            t0 = time.time()
            bundle = build_target_fold(B, f)
            ds = bundle.test
            xb = ds.x
            tgt_y[B].append(np.asarray(ds.y_std, dtype=np.float64))
            tgt_key[B].append(np.stack([np.asarray(ds.chrom, dtype=np.int64),
                                        np.asarray(ds.pos, dtype=np.int64)], axis=1))
            for A in cells:
                for s in seeds:
                    model = load_model(A, f, s)
                    res = evaluate_split(model, ds, bundle, DEVICE, BATCH)
                    preds[A][B][s].append(np.asarray(res["pred"], dtype=np.float64))
                    del model
            torch.cuda.empty_cache()
            print(f"[{time.time()-t_start:7.0f}s] target={B} fold{f} "
                  f"n={len(ds.y_std)} built+inferred in {time.time()-t0:.0f}s", flush=True)

    # ---- pool folds -> pooled OOF Pearson per (A,B,seed) ----
    yB_pooled = {B: np.concatenate(tgt_y[B]) for B in cells}
    keyB_pooled = {B: np.concatenate(tgt_key[B], axis=0) for B in cells}
    matrix = {A: {B: {} for B in cells} for A in cells}
    for A in cells:
        for B in cells:
            per_seed = {}
            for s in seeds:
                p = np.concatenate(preds[A][B][s])
                per_seed[str(s)] = float(_pearson(p, yB_pooled[B]))
            vals = np.array([per_seed[str(s)] for s in seeds])
            matrix[A][B] = {
                "pearson_mean": float(vals.mean()),
                "pearson_std": float(vals.std(ddof=0)),
                "per_seed": per_seed,
            }

    # ---- diagonal reproduction gate vs clean_oof_seedwise.csv ----
    diag_gate = _diagonal_gate(matrix, cells, seeds)

    # ---- model-free ground-truth IS similarity corr(y_A, y_B) ----
    # verify all cells share the identical OOF bin grid, then correlate directly.
    ref = keyB_pooled[cells[0]]
    aligned = all(np.array_equal(keyB_pooled[c], ref) for c in cells)
    is_sim = {}
    if aligned:
        for i, A in enumerate(cells):
            for B in cells[i + 1:]:
                r = float(_pearson(yB_pooled[A], yB_pooled[B]))
                is_sim[f"{A}|{B}"] = r
    off = [v for v in is_sim.values()]
    is_summary = {
        "aligned_bin_grid": bool(aligned),
        "pairwise": is_sim,
        "off_diag_mean": float(np.mean(off)) if off else None,
        "note": "model-free corr(y_raw^A, y_raw^B) on identical OOF bins; the "
                "biological conservation baseline (no model).",
    }

    # ---- summary numbers ----
    diag = [matrix[c][c]["pearson_mean"] for c in cells]
    offd = [matrix[A][B]["pearson_mean"] for A in cells for B in cells if A != B]
    summary = {
        "design": "pairwise single-cell->single-cell transfer, Choice B "
                  "(target-own scaler), clean 5-fold OOF pooled, 3-seed mean+-sd",
        "cells": cells, "seeds": seeds,
        "matrix_rows_source_cols_target": matrix,
        "diagonal_mean_within_cell": float(np.mean(diag)),
        "offdiagonal_mean_transfer": float(np.mean(offd)),
        "mean_transfer_drop": float(np.mean(diag) - np.mean(offd)),
        "diagonal_reproduction_gate": diag_gate,
        "is_similarity_model_free": is_summary,
        "transfer_vs_conservation_check": {
            "offdiag_transfer_mean": float(np.mean(offd)),
            "offdiag_IS_similarity_mean": is_summary["off_diag_mean"],
            "transfer_minus_conservation": (
                float(np.mean(offd) - is_summary["off_diag_mean"])
                if is_summary["off_diag_mean"] is not None else None),
            "note": "if negative, model transfers WORSE than trivially copying "
                    "source IS, i.e. the model-free conservation control.",
        },
    }
    (OUT / "transfer_matrix_choiceB.json").write_text(json.dumps(summary, indent=2))
    (OUT / "is_similarity.json").write_text(json.dumps(is_summary, indent=2))
    _print_report(summary, cells)
    return 0


def _diagonal_gate(matrix, cells, seeds):
    """Compare A=B diagonal to clean_oof_seedwise.csv within-cell pooled values."""
    csv = ROOT / "results/deepis_direct/clean_outer_cv/clean_oof_seedwise.csv"
    ref = {}
    if csv.exists():
        import csv as _csv
        rows = list(_csv.DictReader(open(csv)))
        # find a per-(cell,seed) pooled pearson column heuristically
        cols = rows[0].keys() if rows else []
        pcol = next((c for c in cols if "pool" in c.lower() and "pear" in c.lower()), None)
        if pcol is None:
            pcol = next((c for c in cols if "pearson" in c.lower()), None)
        cellcol = next((c for c in cols if c.lower() == "cell"), None)
        acol = next((c for c in cols if c.lower() == "analysis"), None)
        if pcol and cellcol:
            for r in rows:
                # only the raw insulation-score pooled rows (not deviation etc.)
                if acol is not None and r.get(acol) != "raw_is":
                    continue
                try:
                    ref.setdefault(r[cellcol], []).append(float(r[pcol]))
                except (ValueError, TypeError):
                    pass
    gate = {}
    for c in cells:
        got = matrix[c][c]["pearson_mean"]
        exp = float(np.mean(ref[c])) if c in ref and ref[c] else None
        gate[c] = {"diagonal_recomputed": got, "clean_oof_csv_mean": exp,
                   "abs_diff": (abs(got - exp) if exp is not None else None),
                   "ok": (exp is not None and abs(got - exp) <= 5e-3)}
    return gate


def _print_report(summary, cells):
    m = summary["matrix_rows_source_cols_target"]
    print("\n==== Fig7 pairwise transfer matrix (Choice B, raw Pearson, 3-seed mean) ====")
    print("rows=SOURCE(train)  cols=TARGET(test)")
    print(f"{'src\\\\tgt':<10}" + "".join(f"{c:>10}" for c in cells))
    for A in cells:
        print(f"{A:<10}" + "".join(f"{m[A][B]['pearson_mean']:>10.4f}" for B in cells))
    print(f"\ndiagonal(within-cell) mean = {summary['diagonal_mean_within_cell']:.4f}")
    print(f"off-diagonal(transfer) mean = {summary['offdiagonal_mean_transfer']:.4f}")
    print(f"mean transfer drop          = {summary['mean_transfer_drop']:.4f}")
    print("\n-- diagonal reproduction gate (must match clean_oof_seedwise.csv) --")
    for c, g in summary["diagonal_reproduction_gate"].items():
        flag = "OK" if g["ok"] else "*** MISMATCH ***"
        print(f"  {c:8s} recomputed={g['diagonal_recomputed']:.4f} "
              f"csv={g['clean_oof_csv_mean']} {flag}")
    lm = summary["transfer_vs_conservation_check"]
    print("\n-- Control: transfer vs model-free IS conservation --")
    print(f"  transfer off-diag mean       = {lm['offdiag_transfer_mean']}")
    print(f"  IS-similarity off-diag mean  = {lm['offdiag_IS_similarity_mean']}")
    print(f"  transfer - conservation      = {lm['transfer_minus_conservation']} "
          f"({'BELOW conservation' if (lm['transfer_minus_conservation'] or 0) < 0 else 'above conservation'})")


if __name__ == "__main__":
    raise SystemExit(main())
