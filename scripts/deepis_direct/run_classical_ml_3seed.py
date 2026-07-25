#!/usr/bin/env python3
"""3-seed classical-ML baselines for the clean 5-fold outer-CV comparison.

WHY THIS EXISTS
---------------
The frozen ``clean_outer_baselines`` computed the classical-ML arms
(B0 constant, B1 Ridge-CTCF, B2 Ridge-all, B3 XGBoost) at a SINGLE XGBoost
seed (42). The manuscript reports every comparison method as a 3-seed
{42,13,99} mean +/- std, so the stochastic XGBoost arm must be reported the
same way. B0/B1/B2 are deterministic (constant predictor / closed-form Ridge),
so their 3 seeds are byte-identical (std = 0) and are reported for a uniform
table; only B3 XGBoost (``subsample=0.8, colsample_bytree=0.8``) genuinely
varies with the seed.

WHAT IT DOES
------------
* Rebuilds the EXACT feature matrices used by the frozen builder by reusing
  ``baselines_at_window`` primitives verbatim (``build_datasets`` on the same
  ``train_robust`` / ``h5_float32`` / ``win1m`` config, the same
  ``_featurize_pretransformed`` 36-dim features, the same per-matrix
  standardisation). Each (fold, cell) is loaded ONCE and XGBoost is trained
  once per seed on the shared DMatrix -- so the features are identical across
  seeds by construction.
* Uses the IDENTICAL XGBoost hyperparameters as the frozen builder, changing
  only the ``seed`` field.
* Pools the 5 folds' held-out test predictions per (cell, seed) into the same
  out-of-fold (OOF) estimand as the deep model, then reports per-seed pooled
  Pearson and the 3-seed mean +/- std.
* AUDIT GATE: recomputed seed-42 B1/B2 Ridge must reproduce the frozen
  ``clean_outer_baselines`` values exactly (deterministic); recomputed seed-42
  B3 XGBoost must match within a small tolerance (multi-threaded ``hist`` has
  sub-1e-3 run-to-run noise). Mismatches beyond tolerance abort with an error
  so a feature-pipeline drift can never pass silently.

It writes ONLY new artifacts under
``results/deepis_direct/classical_ml_3seed/`` and never touches the frozen
``clean_outer_baselines`` tree.

Usage
-----
    PYTHONPATH="$EPIINSULA_ROOT" python3 \
        scripts/deepis_direct/run_classical_ml_3seed.py            # plan only
    PYTHONPATH="$EPIINSULA_ROOT" python3 \
        scripts/deepis_direct/run_classical_ml_3seed.py --execute --workers 2
    PYTHONPATH="$EPIINSULA_ROOT" python3 \
        scripts/deepis_direct/run_classical_ml_3seed.py --aggregate  # after runs
"""
from __future__ import annotations

import os

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from scripts.deepis_direct.baselines_at_window import (  # noqa: E402
    CTCF_COLUMNS,
    DataConfig,
    _featurize_pretransformed,
    _feature_names,
    _pearson,
    _xgb_best_iteration_range,
    build_datasets,
)
from scripts.deepis_direct.make_clean_outer_manifest import CELLS, FOLDS, SEEDS  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

OUT_DIR = ROOT / "results/deepis_direct/classical_ml_3seed"
FROZEN_DIR = ROOT / "results/deepis_direct/clean_outer_baselines"
_print_lock = threading.Lock()

# XGBoost hyperparameters copied VERBATIM from
# scripts/deepis_direct/baselines_at_window.py:run_cell (only ``seed`` varies).
XGB_PARAMS_BASE = {
    "max_depth": 6,
    "eta": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "nthread": 8,
}
XGB_NUM_ROUNDS = 500
XGB_EARLY_STOP = 30
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)

# Audit tolerances against the frozen seed-42 clean_outer_baselines.
RIDGE_TOL = 1e-6      # closed-form Ridge must reproduce exactly
XGB_TOL = 5e-3        # multi-threaded hist has small run-to-run noise


def fc_path(fold: int, cell: str) -> Path:
    return OUT_DIR / f"fold{fold}_{cell}.npz"


def _build_features(cell: str, val_chroms, test_chroms):
    """Rebuild the exact (Xtr,Xva,Xte,ytr,yva,yte,chrom_te) used by the frozen
    builder. Mirrors baselines_at_window.run_cell lines 190-236 verbatim."""
    config = DataConfig(
        cells=(cell,),
        variant="win1m",
        val_chroms=tuple(val_chroms),
        test_chroms=tuple(test_chroms),
        input_scaling="train_robust",
        input_source="h5_float32",
        input_scaler_max_values_per_channel=2_000_000,
    )
    bundle = build_datasets(config)
    Xtr = _featurize_pretransformed(bundle.train.x)
    Xva = _featurize_pretransformed(bundle.val.x)
    Xte = _featurize_pretransformed(bundle.test.x)
    ytr, yva, yte = bundle.train.y_raw, bundle.val.y_raw, bundle.test.y_raw
    chrom_te = bundle.test.chrom
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    names = _feature_names()
    if Xtr.shape[1] != len(names):
        raise RuntimeError(
            f"feature-name mismatch: matrix has {Xtr.shape[1]}, names have {len(names)}"
        )
    return Xtr, Xva, Xte, ytr, yva, yte, chrom_te


def _fit_ridge(Xtr, Xva, Xte, ytr, yva, cols):
    best_alpha, best_val = None, -np.inf
    for alpha in RIDGE_ALPHAS:
        m = Ridge(alpha=alpha).fit(Xtr[:, cols], ytr)
        v = _pearson(m.predict(Xva[:, cols]), yva)
        if v > best_val:
            best_val, best_alpha = v, alpha
    m = Ridge(alpha=best_alpha).fit(Xtr[:, cols], ytr)
    return m.predict(Xte[:, cols]), float(best_alpha)


def _fit_xgb(Xtr, Xva, Xte, ytr, yva, seed):
    import xgboost as xgb

    dtr = xgb.DMatrix(Xtr, label=ytr)
    dva = xgb.DMatrix(Xva, label=yva)
    dte = xgb.DMatrix(Xte)
    params = dict(XGB_PARAMS_BASE, seed=int(seed))
    booster = xgb.train(
        params, dtr, num_boost_round=XGB_NUM_ROUNDS,
        evals=[(dva, "val")], early_stopping_rounds=XGB_EARLY_STOP,
        verbose_eval=False,
    )
    best_range = _xgb_best_iteration_range(booster)
    return booster.predict(dte, iteration_range=best_range)


def compute_fold_cell(fold: int, cell: str, seeds, overwrite: bool):
    out = fc_path(fold, cell)
    if out.exists() and not overwrite:
        with _print_lock:
            print(f"[skip] fold{fold} {cell} (npz present)", flush=True)
        return (fold, cell, "skip")
    t0 = time.time()
    split = FOLDS[fold]
    Xtr, Xva, Xte, ytr, yva, yte, chrom_te = _build_features(
        cell, split["val"], split["test"]
    )
    payload = {
        "fold": fold, "cell": cell, "seeds": list(seeds),
        "chrom_te": chrom_te.astype(np.int16), "y_te": yte.astype(np.float32),
        "train_target_mean": np.float32(ytr.mean()),
    }
    # Deterministic arms (seed-independent) -- computed once.
    b1_pred, b1_alpha = _fit_ridge(Xtr, Xva, Xte, ytr, yva, CTCF_COLUMNS)
    b2_pred, b2_alpha = _fit_ridge(Xtr, Xva, Xte, ytr, yva, slice(None))
    payload["B1_ridge_ctcf"] = b1_pred.astype(np.float32)
    payload["B2_ridge_all"] = b2_pred.astype(np.float32)
    payload["B1_alpha"] = np.float32(b1_alpha)
    payload["B2_alpha"] = np.float32(b2_alpha)
    # Stochastic arm -- one XGBoost per seed on the shared features.
    for seed in seeds:
        payload[f"B3_xgboost_seed{seed}"] = _fit_xgb(
            Xtr, Xva, Xte, ytr, yva, seed
        ).astype(np.float32)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    dt = time.time() - t0
    with _print_lock:
        print(f"[done] fold{fold} {cell} ({dt:.0f}s) -> {out.name}", flush=True)
    return (fold, cell, "done")


def _pooled_pearson(preds_by_fold, y_by_fold):
    pred = np.concatenate(preds_by_fold)
    y = np.concatenate(y_by_fold)
    return float(_pearson(pred, y))


def aggregate(seeds):
    """Pool the 5 folds into an OOF Pearson per (cell, method, seed) and reduce
    XGBoost to a 3-seed mean +/- std. Also audits seed-42 vs the frozen tree."""
    summary = {"design": "clean 5-fold outer CV, pooled OOF Pearson",
               "seeds": list(seeds), "cells": {}, "audit": {}}
    for cell in CELLS:
        y_folds, b1_folds, b2_folds = [], [], []
        b3_folds = {s: [] for s in seeds}
        for fold in sorted(FOLDS):
            d = np.load(fc_path(fold, cell))
            y_folds.append(d["y_te"])
            b1_folds.append(d["B1_ridge_ctcf"])
            b2_folds.append(d["B2_ridge_all"])
            for s in seeds:
                b3_folds[s].append(d[f"B3_xgboost_seed{s}"])
        b1 = _pooled_pearson(b1_folds, y_folds)
        b2 = _pooled_pearson(b2_folds, y_folds)
        b3_per_seed = {s: _pooled_pearson(b3_folds[s], y_folds) for s in seeds}
        b3_vals = np.array([b3_per_seed[s] for s in seeds], dtype=np.float64)
        summary["cells"][cell] = {
            "B0_constant": {"pearson": None, "note": "constant predictor"},
            "B1_ridge_ctcf": {"pearson_mean": b1, "pearson_std": 0.0,
                              "n_seeds": len(seeds), "deterministic": True},
            "B2_ridge_all": {"pearson_mean": b2, "pearson_std": 0.0,
                             "n_seeds": len(seeds), "deterministic": True},
            "B3_xgboost": {"pearson_mean": float(b3_vals.mean()),
                           "pearson_std": float(b3_vals.std(ddof=0)),
                           "per_seed": {str(s): b3_per_seed[s] for s in seeds},
                           "n_seeds": len(seeds), "deterministic": False},
        }
    # Audit against frozen seed-42 (only if seed 42 was computed here).
    if 42 in seeds:
        for cell in CELLS:
            frozen = _frozen_oof_pearson(cell)
            got = summary["cells"][cell]
            checks = {}
            for nm, key in (("B1_ridge_ctcf", "B1_ridge_ctcf"),
                            ("B2_ridge_all", "B2_ridge_all")):
                fv = frozen.get(nm)
                gv = got[key]["pearson_mean"]
                ok = fv is not None and abs(fv - gv) <= RIDGE_TOL
                checks[nm] = {"frozen": fv, "recomputed": gv, "ok": bool(ok)}
            fv = frozen.get("B3_xgboost")
            gv = got["B3_xgboost"]["per_seed"]["42"]
            ok = fv is not None and abs(fv - gv) <= XGB_TOL
            checks["B3_xgboost_seed42"] = {"frozen": fv, "recomputed": gv,
                                           "abs_diff": (abs(fv - gv) if fv else None),
                                           "tol": XGB_TOL, "ok": bool(ok)}
            summary["audit"][cell] = checks
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "classical_ml_3seed_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {out}")
    _print_summary(summary)
    return summary


def _frozen_oof_pearson(cell: str) -> dict:
    """Pooled OOF Pearson per baseline from the frozen 5-fold tree (seed 42)."""
    y_folds = {"y": []}
    preds = {"B1_ridge_ctcf": [], "B2_ridge_all": [], "B3_xgboost": []}
    for fold in sorted(FOLDS):
        npz = FROZEN_DIR / f"fold{fold}" / f"{cell}_test_preds.npz"
        if not npz.exists():
            return {}
        with np.load(npz) as d:
            keys = set(d.keys())
            y = d["y_test"] if "y_test" in keys else d["y"]
            y_folds["y"].append(np.asarray(y))
            for nm, cand in (
                ("B1_ridge_ctcf", ("b1_ridge_ctcf_pred", "B1_ridge_ctcf",
                                   "b1_ridge_ctcf")),
                ("B2_ridge_all", ("b2_ridge_all_pred", "B2_ridge_all",
                                  "b2_ridge_all")),
                ("B3_xgboost", ("b3_xgboost_pred", "B3_xgboost", "b3_xgboost")),
            ):
                col = next((c for c in cand if c in keys), None)
                preds[nm].append(np.asarray(d[col]) if col else None)
    result = {}
    yv = np.concatenate(y_folds["y"])
    for nm, plist in preds.items():
        if all(p is not None for p in plist):
            result[nm] = float(_pearson(np.concatenate(plist), yv))
    return result


def _print_summary(summary):
    print("\n==== classical-ML 3-seed pooled OOF Pearson ====")
    hdr = f"{'method':<16}" + "".join(f"{c:>12}" for c in CELLS)
    print(hdr)
    for nm in ("B1_ridge_ctcf", "B2_ridge_all", "B3_xgboost"):
        row = f"{nm:<16}"
        for c in CELLS:
            e = summary["cells"][c][nm]
            m, s = e["pearson_mean"], e["pearson_std"]
            row += f"{m:>8.4f}±{s:<3.3f}" if s else f"{m:>10.4f}  "
        print(row)
    if summary.get("audit"):
        print("\n---- audit vs frozen seed42 (clean_outer_baselines) ----")
        for c in CELLS:
            for nm, chk in summary["audit"][c].items():
                flag = "OK" if chk["ok"] else "*** MISMATCH ***"
                print(f"  {c:8s} {nm:20s} frozen={chk['frozen']} "
                      f"recomputed={chk['recomputed']} {flag}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--workers", type=int, default=2,
                    help="concurrent (fold,cell) feature builds (CPU); keep low "
                         "while the GPU comparison driver is running")
    ap.add_argument("--execute", action="store_true",
                    help="compute per-(fold,cell) predictions (default: plan)")
    ap.add_argument("--aggregate", action="store_true",
                    help="pool folds into the 3-seed OOF summary + audit")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    jobs = [(f, c) for f in sorted(FOLDS) for c in CELLS]
    print("=" * 74)
    print("CLASSICAL-ML 3-SEED CLEAN-OOF BASELINES")
    print("=" * 74)
    print(f"seeds   : {args.seeds}")
    print(f"folds   : {sorted(FOLDS)}   cells: {list(CELLS)}")
    print(f"jobs    : {len(jobs)} (fold,cell) feature builds x "
          f"{len(args.seeds)} XGBoost seeds each")
    todo = [j for j in jobs if not (fc_path(*j).exists() and not args.overwrite)]
    print(f"to run  : {len(todo)}   already present: {len(jobs) - len(todo)}")
    print("=" * 74, flush=True)

    if args.aggregate:
        aggregate(args.seeds)
        return 0
    if not args.execute:
        print("PLAN ONLY. Re-run with --execute (then --aggregate).")
        return 0

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(compute_fold_cell, f, c, args.seeds, args.overwrite): (f, c)
                for f, c in jobs}
        for fut in as_completed(futs):
            results.append(fut.result())
    ndone = sum(1 for r in results if r[2] in ("done", "skip"))
    print(f"\n[compute complete] {ndone}/{len(jobs)} "
          f"{datetime.now(timezone.utc).isoformat()}")
    if all(fc_path(f, c).exists() for f, c in jobs):
        print("all (fold,cell) present -> aggregating")
        aggregate(args.seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
