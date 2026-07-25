"""Recompute shallow baselines (B0-B3) at the LOCKED +/-700 kb window.

Why: the main table mixes windows -- the model is +/-700 kb (M700 runs) but the
baselines in master_summary.json were computed at +/-250 kb (unified). A reviewer
catches a window-inconsistent table in one line. This recomputes B0/B1/B2/B3 on
EXACTLY the model's +/-700 kb input so 'model - XGBoost' is a same-window gain.

Crop is identical to train.py: win1m coarse is (n, 6, 2000) at 1 kb (+/-1000 kb);
keep = 700*2 = 1400 center bins -> cols [300:1700]. arcsinh+clip is elementwise,
so crop-then-transform equals transform-then-crop on the kept bins.

Baseline definitions and hyperparameters are reused verbatim from
src/deepis_direct/baselines.py (featurize, CTCF columns, Ridge alpha grid,
XGBoost params), so only the input window changes.

Output: results/deepis_direct/baselines_win700/{cell}.json
"""
from __future__ import annotations

import os

from datetime import datetime, timezone
import hashlib
import json
import math
import platform
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import scipy
from scipy.stats import pearsonr, spearmanr
import sklearn
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.deepis_direct.baselines import CTCF_COLUMNS, featurize
from src.deepis_direct.data import (
    build_datasets,
    DataConfig,
    EPI_NAMES,
    InputStandardizer,
    fit_input_standardizer,
)

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
CACHE = ROOT / "data/processed/deepis_direct_cache"
CELLS = ("h1hesc", "gm12878", "imr90", "k562")
CHROM_NAME = {i: f"chr{i + 1}" for i in range(22)} | {22: "chrX"}
HALF_KB = 700
CLIP = 30.0
CHUNK = 40000
SOURCE_FILES = (
    "scripts/deepis_direct/baselines_at_window.py",
    "src/deepis_direct/baselines.py",
    "src/deepis_direct/data.py",
)
FEATURE_GROUPS = ("mean", "max", "std", "center", "center_50kb_mean", "center_200kb_mean")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_provenance() -> dict:
    import xgboost as xgb

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "cwd": str(Path.cwd().resolve()),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgb.__version__,
        "source_sha256": {
            relative: _file_sha256(ROOT / relative) for relative in SOURCE_FILES
        },
        "git_commit": None,
        "git_note": "workspace is not a git repository at run time",
    }


def _feature_names() -> list[str]:
    return [f"{group}:{track}" for group in FEATURE_GROUPS for track in EPI_NAMES]


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _xgb_best_iteration_range(booster) -> tuple[int, int]:
    """Return the half-open tree range selected by validation early stopping."""
    return (0, int(booster.best_iteration) + 1)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(pearsonr(a.astype(np.float64), b.astype(np.float64))[0])


def _metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    residual = pred - truth
    return {
        "pearson": _pearson(pred, truth),
        "spearman": (
            float(spearmanr(pred, truth).statistic)
            if pred.size >= 3 and np.std(pred) > 0 and np.std(truth) > 0
            else float("nan")
        ),
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
    }


def _per_chrom(pred: np.ndarray, y: np.ndarray, chrom: np.ndarray) -> dict:
    overall = _metrics(pred, y)
    out = {"overall": overall["pearson"], "overall_metrics": overall,
           "per_chrom_metrics": {}}
    for c in np.unique(chrom):
        m = chrom == c
        key = CHROM_NAME.get(int(c), str(int(c)))
        metrics = _metrics(pred[m], y[m])
        out[key] = metrics["pearson"]
        out["per_chrom_metrics"][key] = metrics
    return out


def _featurize_split(
    x6: np.ndarray,
    rows: np.ndarray,
    cell: str,
    input_standardizer: InputStandardizer | None,
) -> np.ndarray:
    """Crop to +/-700 kb, arcsinh+clip, featurize -- chunked to cap memory."""
    full = x6.shape[-1]                 # 2000
    keep = HALF_KB * 2                  # 1400
    start = (full - keep) // 2          # 300
    feats = []
    for i in range(0, len(rows), CHUNK):
        r = rows[i : i + CHUNK]
        sub = x6[r][:, :, start : start + keep].astype(np.float32)
        if input_standardizer is not None:
            sub = input_standardizer.transform(cell, sub, tuple(range(6)))
        np.arcsinh(sub, out=sub)
        np.clip(sub, -CLIP, CLIP, out=sub)
        feats.append(featurize(sub))
    return np.concatenate(feats, axis=0)


def _featurize_pretransformed(x6: np.ndarray) -> np.ndarray:
    """Crop and featurize loader output that is already scaled/arcsinh/clipped."""
    full = x6.shape[-1]
    keep = HALF_KB * 2
    start = (full - keep) // 2
    feats = []
    for row_start in range(0, len(x6), CHUNK):
        sub = x6[row_start : row_start + CHUNK, :, start : start + keep]
        feats.append(featurize(np.asarray(sub, dtype=np.float32)))
    return np.concatenate(feats, axis=0)


def run_cell(
    cell: str,
    val_chroms=None,
    test_chroms=None,
    outdir: Path | None = None,
    input_scaling: str = "train_robust",
    input_source: str = "h5_float32",
    input_scaler_max_values_per_channel: int = 2_000_000,
) -> dict:
    started = time.time()
    run_provenance = _run_provenance()
    config = DataConfig(
        cells=(cell,),
        variant="win1m",
        val_chroms=tuple(val_chroms) if val_chroms is not None else None,
        test_chroms=tuple(test_chroms) if test_chroms is not None else None,
        input_scaling=input_scaling,
        input_source=input_source,
        input_scaler_max_values_per_channel=input_scaler_max_values_per_channel,
    )
    if input_source == "h5_float32":
        bundle = build_datasets(config)
        input_standardizer = bundle.input_standardizer
        Xtr = _featurize_pretransformed(bundle.train.x)
        Xva = _featurize_pretransformed(bundle.val.x)
        Xte = _featurize_pretransformed(bundle.test.x)
        ytr, yva, yte = bundle.train.y_raw, bundle.val.y_raw, bundle.test.y_raw
        chrom_te, pos_te = bundle.test.chrom, bundle.test.pos
        chrom_va, pos_va = bundle.val.chrom, bundle.val.pos
    else:
        input_standardizer = fit_input_standardizer(config)
        with np.load(CACHE / f"win1m_{cell}.npz") as d:
            x6 = d["x6"]
            y = d["y"][:].astype(np.float32)
            split = d["split"][:].astype(np.int8)
            valid = d["valid"][:].astype(bool)
            chrom = d["chrom"][:].astype(np.int16)
            pos = d["pos"][:].astype(np.int64)
            if val_chroms is not None and test_chroms is not None:
                val_s, test_s = set(val_chroms), set(test_chroms)
                train_s = set(range(22)) - val_s - test_s
                rows = {
                    "train": np.nonzero(np.isin(chrom, list(train_s)) & valid)[0],
                    "val": np.nonzero(np.isin(chrom, list(val_s)) & valid)[0],
                    "test": np.nonzero(np.isin(chrom, list(test_s)) & valid)[0],
                }
            else:
                rows = {s: np.nonzero((split == k) & valid)[0]
                        for s, k in (("train", 0), ("val", 1), ("test", 2))}
            Xtr = _featurize_split(x6, rows["train"], cell, input_standardizer)
            Xva = _featurize_split(x6, rows["val"], cell, input_standardizer)
            Xte = _featurize_split(x6, rows["test"], cell, input_standardizer)
        ytr, yva, yte = y[rows["train"]], y[rows["val"]], y[rows["test"]]
        chrom_te, pos_te = chrom[rows["test"]], pos[rows["test"]]
        chrom_va, pos_va = chrom[rows["val"]], pos[rows["val"]]

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    feature_names = _feature_names()
    if Xtr.shape[1] != len(feature_names):
        raise RuntimeError(
            f"feature-name mismatch: matrix has {Xtr.shape[1]}, names have {len(feature_names)}"
        )

    results: dict[str, dict] = {}
    train_mean = float(ytr.mean())
    constant_pred = np.full_like(yte, train_mean)
    results["B0_constant"] = _per_chrom(constant_pred, yte, chrom_te)
    results["B0_constant"]["train_target_mean"] = train_mean

    # Raw per-locus test predictions, kept alongside the aggregate Pearson blocks
    # so a downstream script can pair them with the deep model's own per-locus
    # test predictions (same chrom/pos) for a same-index block-bootstrap
    # significance test -- comparing aggregate Pearson numbers alone cannot
    # support a paired test.
    ridge_test_preds: dict[str, np.ndarray] = {}
    ridge_val_preds: dict[str, np.ndarray] = {}
    ridge_artifacts: dict[str, dict] = {}
    for name, cols in (("B1_ridge_ctcf", CTCF_COLUMNS), ("B2_ridge_all", slice(None))):
        best_alpha, best_val = None, -np.inf
        for alpha in (0.1, 1.0, 10.0, 100.0):
            m = Ridge(alpha=alpha).fit(Xtr[:, cols], ytr)
            v = _pearson(m.predict(Xva[:, cols]), yva)
            if v > best_val:
                best_val, best_alpha = v, alpha
        m = Ridge(alpha=best_alpha).fit(Xtr[:, cols], ytr)
        te_pred = m.predict(Xte[:, cols])
        ridge_test_preds[name] = te_pred
        ridge_val_preds[name] = m.predict(Xva[:, cols])
        column_indices = (
            np.arange(Xtr.shape[1], dtype=np.int16)
            if isinstance(cols, slice)
            else np.asarray(cols, dtype=np.int16)
        )
        ridge_artifacts[name] = {
            "columns": column_indices,
            "alpha": float(best_alpha),
            "coef": np.asarray(m.coef_, dtype=np.float64),
            "intercept": float(m.intercept_),
        }
        block = _per_chrom(te_pred, yte, chrom_te)
        block["alpha"] = float(best_alpha)
        block["validation_pearson"] = float(best_val)
        results[name] = block

    import xgboost as xgb
    dtr, dva, dte = xgb.DMatrix(Xtr, label=ytr), xgb.DMatrix(Xva, label=yva), xgb.DMatrix(Xte)
    params = {"max_depth": 6, "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
              "objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist",
              "seed": 42, "nthread": 8}
    booster = xgb.train(params, dtr, num_boost_round=500, evals=[(dva, "val")],
                        early_stopping_rounds=30, verbose_eval=False)
    best_iteration = int(booster.best_iteration)
    best_range = _xgb_best_iteration_range(booster)
    xgb_test_pred = booster.predict(dte, iteration_range=best_range)
    xgb_val_pred = booster.predict(dva, iteration_range=best_range)
    results["B3_xgboost"] = _per_chrom(xgb_test_pred, yte, chrom_te)
    results["B3_xgboost"].update({
        "validation_rmse_best_score": float(booster.best_score),
        "best_iteration_zero_based": best_iteration,
        "prediction_iteration_range": list(best_range),
        "params": params,
    })

    outdir = outdir or (ROOT / "results/deepis_direct/baselines_win700")
    outdir.mkdir(parents=True, exist_ok=True)
    predictions_path = outdir / f"{cell}_test_preds.npz"
    np.savez_compressed(
        predictions_path,
        y=yte.astype(np.float32),
        chrom=chrom_te.astype(np.int16),
        pos=pos_te.astype(np.int64),
        b1_ridge_ctcf_pred=ridge_test_preds["B1_ridge_ctcf"].astype(np.float32),
        b2_ridge_all_pred=ridge_test_preds["B2_ridge_all"].astype(np.float32),
        b3_xgboost_pred=xgb_test_pred.astype(np.float32),
        # val-split predictions too: boundary-detection prominence must be
        # selected on val (never on test) for a fair like-for-like comparison
        # against the deep model, which selects its own prominence on val.
        y_val=yva.astype(np.float32),
        chrom_val=chrom_va.astype(np.int16),
        pos_val=pos_va.astype(np.int64),
        b1_ridge_ctcf_pred_val=ridge_val_preds["B1_ridge_ctcf"].astype(np.float32),
        b2_ridge_all_pred_val=ridge_val_preds["B2_ridge_all"].astype(np.float32),
        b3_xgboost_pred_val=xgb_val_pred.astype(np.float32),
    )

    ridge_path = outdir / f"{cell}_ridge_models.npz"
    np.savez_compressed(
        ridge_path,
        feature_mean=mu.astype(np.float32),
        feature_std=sd.astype(np.float32),
        feature_names=np.asarray(feature_names),
        b0_train_target_mean=np.asarray(train_mean, dtype=np.float64),
        b1_columns=ridge_artifacts["B1_ridge_ctcf"]["columns"],
        b1_alpha=np.asarray(ridge_artifacts["B1_ridge_ctcf"]["alpha"], dtype=np.float64),
        b1_coef=ridge_artifacts["B1_ridge_ctcf"]["coef"],
        b1_intercept=np.asarray(ridge_artifacts["B1_ridge_ctcf"]["intercept"], dtype=np.float64),
        b2_columns=ridge_artifacts["B2_ridge_all"]["columns"],
        b2_alpha=np.asarray(ridge_artifacts["B2_ridge_all"]["alpha"], dtype=np.float64),
        b2_coef=ridge_artifacts["B2_ridge_all"]["coef"],
        b2_intercept=np.asarray(ridge_artifacts["B2_ridge_all"]["intercept"], dtype=np.float64),
    )
    xgboost_path = outdir / f"{cell}_xgboost.json"
    booster.save_model(xgboost_path)

    return {
        "cell": cell,
        "window_half_kb": HALF_KB,
        "n_test": int(len(yte)),
        "input_scaling": input_scaling,
        "input_source": input_source,
        "data_config": {
            "cells": [cell],
            "variant": config.variant,
            "val_chroms": list(config.val_chroms) if config.val_chroms is not None else None,
            "test_chroms": list(config.test_chroms) if config.test_chroms is not None else None,
            "input_scaling": config.input_scaling,
            "input_source": config.input_source,
            "input_scaler_max_values_per_channel": config.input_scaler_max_values_per_channel,
        },
        "feature_names": feature_names,
        "input_standardizer": (
            input_standardizer.as_dict() if input_standardizer is not None else None
        ),
        "baselines": results,
        "run_provenance": run_provenance,
        "artifacts": {
            "predictions": str(predictions_path.relative_to(ROOT)),
            "predictions_sha256": _file_sha256(predictions_path),
            "ridge_models": str(ridge_path.relative_to(ROOT)),
            "ridge_models_sha256": _file_sha256(ridge_path),
            "xgboost_model": str(xgboost_path.relative_to(ROOT)),
            "xgboost_model_sha256": _file_sha256(xgboost_path),
        },
        "wall_time_sec": time.time() - started,
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-chroms", nargs="*", type=int, default=None)
    ap.add_argument("--test-chroms", nargs="*", type=int, default=None)
    ap.add_argument("--out-name", default="all_baselines_win700.json")
    ap.add_argument("--sub-dir", default="baselines_win700")
    ap.add_argument("--input-scaling", choices=["train_robust", "legacy_h5"],
                    default="train_robust")
    ap.add_argument("--input-source", choices=["h5_float32", "cache_float16"],
                    default="h5_float32")
    ap.add_argument("--input-scaler-max-values-per-channel", type=int,
                    default=2_000_000)
    ap.add_argument("--cells", nargs="+", choices=list(CELLS), default=list(CELLS))
    args = ap.parse_args()
    outdir = ROOT / "results/deepis_direct" / args.sub_dir
    outdir.mkdir(parents=True, exist_ok=True)
    allrep = {}
    for cell in args.cells:
        rep = run_cell(
            cell, val_chroms=args.val_chroms, test_chroms=args.test_chroms,
            outdir=outdir, input_scaling=args.input_scaling,
            input_source=args.input_source,
            input_scaler_max_values_per_channel=args.input_scaler_max_values_per_channel,
        )
        (outdir / f"{cell}.json").write_text(
            json.dumps(_json_safe(rep), indent=2, allow_nan=False)
        )
        allrep[cell] = rep
        b = rep["baselines"]
        print(f"{cell:9s} B0={b['B0_constant']['overall']:.3f} "
              f"B1={b['B1_ridge_ctcf']['overall']:.3f} "
              f"B2={b['B2_ridge_all']['overall']:.3f} "
              f"B3_xgb={b['B3_xgboost']['overall']:.3f}", flush=True)
    (outdir / args.out_name).write_text(
        json.dumps(_json_safe(allrep), indent=2, allow_nan=False)
    )
    print(f"written: {outdir}/{args.out_name}")
    print(f"per-locus test predictions written: {outdir}/{{cell}}_test_preds.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
