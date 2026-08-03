#!/usr/bin/env python3
"""Multi-seed classical-ML baselines for the five-fold outer-CV comparison.

WHY THIS EXISTS
---------------
B0 is a constant predictor, B1 and B2 are Ridge models, and B3 is XGBoost.
Ridge is deterministic; XGBoost is evaluated for every requested seed.

WHAT IT DOES
------------
* Rebuilds feature matrices by reusing the public baseline primitives
  (``build_datasets`` on the same ``train_robust`` / ``h5_float32`` / ``win1m`` config, the same
  ``_featurize_pretransformed`` 36-dim features, the same per-matrix
  standardisation). Each (fold, cell) is loaded ONCE and XGBoost is trained
  once per seed on the shared DMatrix -- so the features are identical across
  seeds by construction.
* Keeps all XGBoost hyperparameters fixed while changing only ``seed``.
* Pools the 5 folds' held-out test predictions per (cell, seed) into the same
  out-of-fold (OOF) estimand as the deep model, then reports per-seed pooled
  Pearson and the requested-seed mean +/- std.
* Optional audit gate: when ``--audit-dir`` points to an independently retained
  seed-42 result tree, Ridge values must match exactly and XGBoost within a small
  tolerance. Without that external tree the audit is recorded as ``not_run``.

It writes artifacts only under ``results/classical_ml/``.

Usage
-----
    python3 scripts/run_classical_ml.py                         # plan only
    python3 scripts/run_classical_ml.py --execute --workers 2
    python3 scripts/run_classical_ml.py --aggregate             # after runs
    python3 scripts/run_classical_ml.py --aggregate \
        --audit-dir /path/to/reference_baselines                 # optional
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

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))


sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_features import (  # noqa: E402
    CTCF_COLUMNS,
    DataConfig,
    _featurize_pretransformed,
    _feature_names,
    _pearson,
    _xgb_best_iteration_range,
    build_datasets,
)
from make_cv_manifest import CELLS, FOLDS, SEEDS  # noqa: E402
from result_contract import _expected_test_rows  # noqa: E402
from run_crossval import FREEZE, verify_freeze  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

OUT_DIR = ROOT / "results/classical_ml"
_print_lock = threading.Lock()

# XGBoost hyperparameters copied VERBATIM from
# scripts/baseline_features.py:run_cell (only ``seed`` varies).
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

# Audit tolerances for an optional independently retained seed-42 result tree.
RIDGE_TOL = 1e-6      # closed-form Ridge must reproduce exactly
XGB_TOL = 5e-3        # multi-threaded hist has small run-to-run noise


def normalize_seeds(seeds) -> tuple[int, ...]:
    normalized = tuple(sorted({int(seed) for seed in seeds}))
    if not normalized:
        raise ValueError("at least one seed is required")
    return normalized


def seed_tag(seeds) -> str:
    return "-".join(str(seed) for seed in normalize_seeds(seeds))


def fc_path(fold: int, cell: str, seeds) -> Path:
    return OUT_DIR / f"fold{fold}_{cell}_seeds{seed_tag(seeds)}.npz"


def _fold_cell_status(fold: int, cell: str, seeds) -> tuple[bool, str]:
    """Validate a resumable fold/cell archive against its exact data rows."""
    seeds = normalize_seeds(seeds)
    path = fc_path(fold, cell, seeds)
    try:
        if not path.is_file():
            raise ValueError("missing archive")
        expected = _expected_test_rows(ROOT, cell, tuple(FOLDS[fold]["test"]))
        required = {
            "fold", "cell", "seeds", "chrom", "pos", "cell_index", "y_raw",
            "train_target_mean", "freeze_manifest_sha256", "B1_ridge_ctcf",
            "B2_ridge_all", "B1_alpha", "B2_alpha",
            *(f"B3_xgboost_seed{seed}" for seed in seeds),
        }
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != required:
                raise ValueError("archive member set mismatch")
            payload = {key: np.asarray(archive[key]) for key in archive.files}
        if int(payload["fold"]) != fold or str(payload["cell"]) != cell:
            raise ValueError("fold/cell metadata mismatch")
        if tuple(int(x) for x in payload["seeds"].tolist()) != seeds:
            raise ValueError("seed-set mismatch")
        digest = str(payload["freeze_manifest_sha256"])
        expected_digest = os.environ.get("EPIINSULA_FREEZE_SHA256")
        if len(digest) != 64 or (expected_digest is not None and digest != expected_digest):
            raise ValueError("freeze-manifest binding mismatch")
        identities = {
            "chrom": expected["chrom"], "pos": expected["pos"],
            "y_raw": expected["y_raw"],
        }
        for key, value in identities.items():
            if not np.array_equal(payload[key], value):
                raise ValueError(f"{key} identity mismatch")
        n_test = len(expected["y_raw"])
        if payload["cell_index"].shape != (n_test,) or not np.all(payload["cell_index"] == 0):
            raise ValueError("cell-index identity mismatch")
        for key in ("B1_ridge_ctcf", "B2_ridge_all", *(f"B3_xgboost_seed{s}" for s in seeds)):
            if payload[key].shape != (n_test,) or not np.isfinite(payload[key]).all():
                raise ValueError(f"invalid prediction array: {key}")
        if not np.isfinite(float(payload["train_target_mean"])):
            raise ValueError("invalid training-target mean")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return False, str(exc)
    return True, "validated"


def _build_features(cell: str, val_chroms, test_chroms):
    """Rebuild the exact (Xtr,Xva,Xte,ytr,yva,yte,chrom_te) used by the frozen
    builder. Mirrors baseline_features.run_cell lines 190-236 verbatim."""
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
    pos_te = bundle.test.pos
    cell_te = bundle.test.cell
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    names = _feature_names()
    if Xtr.shape[1] != len(names):
        raise RuntimeError(
            f"feature-name mismatch: matrix has {Xtr.shape[1]}, names have {len(names)}"
        )
    return Xtr, Xva, Xte, ytr, yva, yte, chrom_te, pos_te, cell_te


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
    seeds = normalize_seeds(seeds)
    out = fc_path(fold, cell, seeds)
    valid, reason = _fold_cell_status(fold, cell, seeds)
    if valid and not overwrite:
        with _print_lock:
            print(f"[skip] fold{fold} {cell} ({reason})", flush=True)
        return (fold, cell, "skip")
    if out.exists() and not overwrite:
        with _print_lock:
            print(f"[recompute-invalid] fold{fold} {cell}: {reason}", flush=True)
    t0 = time.time()
    split = FOLDS[fold]
    Xtr, Xva, Xte, ytr, yva, yte, chrom_te, pos_te, cell_te = _build_features(
        cell, split["val"], split["test"]
    )
    payload = {
        "fold": np.int16(fold), "cell": np.asarray(cell),
        "seeds": np.asarray(seeds, dtype=np.int64),
        "chrom": chrom_te.astype(np.int16),
        "pos": pos_te.astype(np.int64),
        "cell_index": cell_te.astype(np.int16),
        "y_raw": yte.astype(np.float32),
        "train_target_mean": np.float32(ytr.mean()),
        "freeze_manifest_sha256": np.asarray(
            os.environ.get("EPIINSULA_FREEZE_SHA256", "")
        ),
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


def aggregate(seeds, audit_dir: Path | None = None):
    """Pool the 5 folds into an OOF Pearson per (cell, method, seed) and reduce
    XGBoost to a requested-seed mean +/- std. Optionally audits seed 42 against
    an independently retained result tree."""
    seeds = normalize_seeds(seeds)
    summary = {"design": "five-fold outer CV, pooled OOF Pearson",
               "seeds": list(seeds),
               "freeze_manifest_sha256": os.environ.get("EPIINSULA_FREEZE_SHA256"),
               "cells": {},
               "audit": {"status": "not_run", "reason": "--audit-dir not supplied"}}
    for cell in CELLS:
        y_folds, b1_folds, b2_folds = [], [], []
        b3_folds = {s: [] for s in seeds}
        for fold in sorted(FOLDS):
            valid, reason = _fold_cell_status(fold, cell, seeds)
            if not valid:
                raise RuntimeError(f"cannot aggregate fold{fold}/{cell}: {reason}")
            with np.load(fc_path(fold, cell, seeds), allow_pickle=False) as d:
                y_folds.append(np.asarray(d["y_raw"]))
                b1_folds.append(np.asarray(d["B1_ridge_ctcf"]))
                b2_folds.append(np.asarray(d["B2_ridge_all"]))
                for s in seeds:
                    b3_folds[s].append(np.asarray(d[f"B3_xgboost_seed{s}"]))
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
    audit_failures = []
    if audit_dir is not None:
        if 42 not in seeds:
            raise ValueError("--audit-dir requires seed 42 in --seeds")
        audit_cells = {}
        for cell in CELLS:
            frozen = _frozen_oof_pearson(cell, audit_dir)
            if not frozen:
                raise FileNotFoundError(
                    f"incomplete frozen reference for {cell}: {audit_dir}"
                )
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
                                           "abs_diff": (abs(fv - gv) if fv is not None else None),
                                           "tol": XGB_TOL, "ok": bool(ok)}
            audit_cells[cell] = checks
            audit_failures.extend(
                f"{cell}/{name}" for name, check in checks.items() if not check["ok"]
            )
        summary["audit"] = {
            "status": "failed" if audit_failures else "passed",
            "reference_dir": f"<external>/{audit_dir.name}",
            "cells": audit_cells,
            "failures": audit_failures,
        }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"classical_ml_summary_seeds{seed_tag(seeds)}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {out}")
    _print_summary(summary)
    if audit_failures:
        raise RuntimeError(
            "reference audit mismatch: " + ", ".join(audit_failures)
        )
    return summary


def _frozen_oof_pearson(cell: str, audit_dir: Path) -> dict:
    """Pooled OOF Pearson per baseline from the frozen 5-fold tree (seed 42)."""
    y_folds = {"y": []}
    preds = {"B1_ridge_ctcf": [], "B2_ridge_all": [], "B3_xgboost": []}
    for fold in sorted(FOLDS):
        npz = audit_dir / f"fold{fold}" / f"{cell}_test_preds.npz"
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
    print("\n==== classical-ML pooled OOF Pearson ====")
    hdr = f"{'method':<16}" + "".join(f"{c:>12}" for c in CELLS)
    print(hdr)
    for nm in ("B1_ridge_ctcf", "B2_ridge_all", "B3_xgboost"):
        row = f"{nm:<16}"
        for c in CELLS:
            e = summary["cells"][c][nm]
            m, s = e["pearson_mean"], e["pearson_std"]
            row += f"{m:>8.4f}±{s:<3.3f}" if s else f"{m:>10.4f}  "
        print(row)
    audit = summary.get("audit", {})
    print(f"\n---- optional reference audit: {audit.get('status', 'not_run')} ----")
    if audit.get("status") in {"passed", "failed"}:
        for c in CELLS:
            for nm, chk in audit["cells"][c].items():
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
                    help="pool folds into the requested-seed OOF summary + audit")
    ap.add_argument("--audit-dir", type=Path,
                    help="optional independently retained seed-42 baseline directory")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--freeze-manifest", type=Path, default=FREEZE)
    args = ap.parse_args()
    seeds = normalize_seeds(args.seeds)
    if args.workers <= 0:
        raise SystemExit("--workers must be positive")

    freeze_path = (
        args.freeze_manifest
        if args.freeze_manifest.is_absolute()
        else ROOT / args.freeze_manifest
    )
    if args.execute or args.aggregate:
        freeze_digest = verify_freeze(freeze_path)
        os.environ["EPIINSULA_FREEZE_SHA256"] = freeze_digest
        os.environ["EPIINSULA_REQUIRE_FROZEN_SCALERS"] = "1"

    jobs = [(f, c) for f in sorted(FOLDS) for c in CELLS]
    print("=" * 74)
    print("CLASSICAL-ML OUTER-CV BASELINES")
    print("=" * 74)
    print(f"seeds   : {list(seeds)}")
    print(f"folds   : {sorted(FOLDS)}   cells: {list(CELLS)}")
    print(f"jobs    : {len(jobs)} (fold,cell) feature builds x "
          f"{len(seeds)} XGBoost seeds each")
    todo = []
    for fold, cell in jobs:
        valid, _ = _fold_cell_status(fold, cell, seeds)
        if args.overwrite or not valid:
            todo.append((fold, cell))
    print(f"to run  : {len(todo)}   already present: {len(jobs) - len(todo)}")
    print("=" * 74, flush=True)

    if args.aggregate:
        aggregate(seeds, args.audit_dir)
        verify_freeze(freeze_path)
        return 0
    if not args.execute:
        print("PLAN ONLY. Re-run with --execute (then --aggregate).")
        return 0

    results = []
    verify_freeze(freeze_path, verify_input_hashes=False)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(compute_fold_cell, f, c, seeds, args.overwrite): (f, c)
                for f, c in jobs}
        for fut in as_completed(futs):
            results.append(fut.result())
            verify_freeze(freeze_path, verify_input_hashes=False)
    ndone = sum(1 for r in results if r[2] in ("done", "skip"))
    print(f"\n[compute complete] {ndone}/{len(jobs)} "
          f"{datetime.now(timezone.utc).isoformat()}")
    statuses = [_fold_cell_status(f, c, seeds)[0] for f, c in jobs]
    if all(statuses):
        print("all (fold,cell) outputs validated -> aggregating")
        aggregate(seeds, args.audit_dir)
    else:
        raise RuntimeError("one or more fold/cell outputs failed validation")
    verify_freeze(freeze_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
