"""Task-adapted same-input controls inspired by preciseTAD and pTADS families.

Both arms consume the EXACT same window features as the XGBoost baseline
(scripts/baseline_features.py): 6-track +/-700 kb coarse input,
train_robust scaling, the 36-dim featurize() summary (mean/max/std/center/
center_50kb_mean/center_200kb_mean per track), standardized by train mean/std.
Same 5 clean outer folds, same held-out chromosomes, hyperparameters selected on
the validation chromosome only.

Learner families used for these task-adapted controls:
  preciseTAD -> RandomForestRegressor (sklearn), adapted from its native random
                forest to the insulation-score regression target.
  pTADS      -> Random Forest + LASSO, its two native learners blended by a
                convex weight selected on the validation chromosome.

Output per (fold, cell, arm), format identical to the neural arm so Fig3 can pool
them uniformly:
  results/CMP_precisetad_F{f}_{cell}_seed<SEED>/
  results/CMP_ptads_F{f}_{cell}_seed<SEED>/
each with summary.json (test.per_cell_pearson) and test_predictions.npz
(pred_std / y_std / y_raw / cell / chrom / pos).

Training may be subsampled per fold to bound wall time (TRAIN_CAP); prediction is
always on the FULL validation and test splits.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.stats import pearsonr, spearmanr
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso

import os

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline_features import (  # noqa: E402
    _feature_names,
    _featurize_pretransformed,
    HALF_KB,
    CHROM_NAME,
)
from epiinsula.data import DataConfig, EPI_NAMES, build_datasets  # noqa: E402
from epiinsula.provenance import (  # noqa: E402
    git_provenance,
    portable_command,
    portable_cwd,
)
from make_cv_manifest import CELLS, FOLDS  # noqa: E402
from result_contract import validate_tabular_run  # noqa: E402
from run_crossval import FREEZE, verify_freeze  # noqa: E402

SEED = 42
N_JOBS = 24
TRAIN_CAP = 120_000  # subsample training only; predictions always on full split

RF_GRID = [
    dict(n_estimators=400, max_depth=None, max_features="sqrt", min_samples_leaf=5),
    dict(n_estimators=400, max_depth=None, max_features=0.5, min_samples_leaf=5),
    dict(n_estimators=400, max_depth=None, max_features="sqrt", min_samples_leaf=20),
    dict(n_estimators=400, max_depth=24, max_features="sqrt", min_samples_leaf=5),
]
LASSO_ALPHAS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
BLEND_WEIGHTS = tuple(round(w, 2) for w in np.linspace(0.0, 1.0, 11))  # w on RF


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(pearsonr(a, b)[0])


def _metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    pred = np.asarray(pred, np.float64)
    truth = np.asarray(truth, np.float64)
    resid = pred - truth
    return {
        "pearson": _pearson(pred, truth),
        "spearman": (
            float(spearmanr(pred, truth).statistic)
            if pred.size >= 3 and np.std(pred) > 0 and np.std(truth) > 0
            else float("nan")
        ),
        "rmse": float(np.sqrt(np.mean(resid * resid))),
        "mae": float(np.mean(np.abs(resid))),
    }


def _per_chrom(pred: np.ndarray, y: np.ndarray, chrom: np.ndarray) -> dict:
    out = {"overall": _metrics(pred, y)["pearson"], "per_chrom": {}}
    for c in np.unique(chrom):
        m = chrom == c
        out["per_chrom"][CHROM_NAME.get(int(c), str(int(c)))] = _metrics(pred[m], y[m])[
            "pearson"
        ]
    return out


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _run_provenance(cell: str, fold: int) -> dict:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": portable_command([sys.executable, *sys.argv], ROOT),
        "cwd": portable_cwd(ROOT),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "cell": cell,
        "fold": fold,
        "seed": SEED,
        "freeze_manifest_sha256": os.environ.get("EPIINSULA_FREEZE_SHA256"),
        **git_provenance(ROOT),
    }


def _featurize_fold(cell: str, val_chroms, test_chroms):
    """Build the same standardized 36-dim window features as the XGBoost baseline."""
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
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd

    data = {
        "Xtr": Xtr.astype(np.float32),
        "Xva": Xva.astype(np.float32),
        "Xte": Xte.astype(np.float32),
        "ytr": np.asarray(bundle.train.y_std, np.float64),
        "yva": np.asarray(bundle.val.y_std, np.float64),
        "yte": np.asarray(bundle.test.y_std, np.float64),
        "yte_raw": np.asarray(bundle.test.y_raw, np.float32),
        "cell_te": np.asarray(bundle.test.cell, np.int16),
        "chrom_te": np.asarray(bundle.test.chrom, np.int16),
        "pos_te": np.asarray(bundle.test.pos, np.int64),
        "feature_mean": mu.astype(np.float64),
        "feature_std": sd.astype(np.float64),
        "y_std_mean": float(bundle.standardizer.mean[cell]),
        "y_std_std": float(bundle.standardizer.std[cell]),
        "input_standardizer": (
            bundle.input_standardizer.as_dict()
            if bundle.input_standardizer is not None
            else None
        ),
    }
    del bundle
    return data


def _train_subsample(n: int, seed: int) -> np.ndarray | None:
    if n <= TRAIN_CAP:
        return None
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=TRAIN_CAP, replace=False))


def _fit_rf_grid(Xtr, ytr, Xva, yva):
    """Fit the RandomForest grid, select on validation Pearson."""
    best = {"val_pearson": -np.inf, "params": None, "model": None}
    trials = []
    for params in RF_GRID:
        model = RandomForestRegressor(
            random_state=SEED, n_jobs=N_JOBS, **params
        ).fit(Xtr, ytr)
        vp = _pearson(model.predict(Xva), yva)
        trials.append({"params": params, "val_pearson": vp})
        if vp > best["val_pearson"]:
            best = {"val_pearson": vp, "params": params, "model": model}
    return best, trials


def _fit_lasso_grid(Xtr, ytr, Xva, yva):
    best = {"val_pearson": -np.inf, "alpha": None, "model": None}
    trials = []
    for alpha in LASSO_ALPHAS:
        model = Lasso(alpha=alpha, max_iter=20000, random_state=SEED).fit(Xtr, ytr)
        vp = _pearson(model.predict(Xva), yva)
        trials.append({"alpha": alpha, "val_pearson": vp})
        if vp > best["val_pearson"]:
            best = {"val_pearson": vp, "alpha": alpha, "model": model}
    return best, trials


def _select_blend(rf_va, lasso_va, yva):
    """Convex blend w*RF + (1-w)*LASSO; select w on validation Pearson."""
    best_w, best_vp = 1.0, -np.inf
    for w in BLEND_WEIGHTS:
        vp = _pearson(w * rf_va + (1.0 - w) * lasso_va, yva)
        if vp > best_vp:
            best_vp, best_w = vp, float(w)
    return best_w, best_vp


def _write_arm(arm, cell, fold, val_chroms, test_chroms, data, pred_std_te,
               selection, prov, wall):
    tag = f"CMP_{arm}_F{fold}_{cell}_seed{SEED}"
    out_dir = ROOT / "results" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    yte = data["yte"]
    per_cell = {cell: _pearson(pred_std_te, yte)}
    per_chrom = _per_chrom(pred_std_te, yte, data["chrom_te"])
    per_chrom_raw = _per_chrom(
        pred_std_te * data["y_std_std"] + data["y_std_mean"],
        data["yte_raw"],
        data["chrom_te"],
    )
    values = np.array([v for v in per_cell.values() if math.isfinite(v)], np.float64)

    np.savez_compressed(
        out_dir / "test_predictions.npz",
        pred_std=pred_std_te.astype(np.float64),
        y_std=yte.astype(np.float32),
        y_raw=data["yte_raw"].astype(np.float32),
        cell=data["cell_te"].astype(np.int16),
        chrom=data["chrom_te"].astype(np.int16),
        pos=data["pos_te"].astype(np.int64),
    )

    summary = {
        "method": arm,
        "method_family": "task_adapted_same_input_control",
        "cells": [cell],
        "fold": fold,
        "seed": SEED,
        "n_parameters": None,
        "test": {
            "per_cell_pearson": per_cell,
            "macro_pearson": float(values.mean()) if values.size else float("nan"),
            "pooled_pearson": _pearson(pred_std_te, yte),
            "per_chrom_pearson_std": per_chrom["per_chrom"],
            "per_chrom_pearson_raw": per_chrom_raw["per_chrom"],
        },
        "selection": selection,
        "data_config": {
            "cells": [cell],
            "input_clip": 30.0,
            "use_arcsinh": True,
            "input_scaling": "train_robust",
            "input_source": "h5_float32",
            "variant": "win1m",
            "coarse_half_kb": HALF_KB,
            "epi_channels": [0, 1, 2, 3, 4, 5],
            "epi_channel_names": list(EPI_NAMES),
            "val_chroms": list(val_chroms),
            "test_chroms": list(test_chroms),
        },
        "feature_names": _feature_names(),
        "y_standardizer": {
            "mean": {cell: data["y_std_mean"]},
            "std": {cell: data["y_std_std"]},
        },
        "input_standardizer": data["input_standardizer"],
        "n_test": int(len(yte)),
        "run_provenance": prov,
        "wall_time_sec": wall,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False)
    )
    return out_dir, per_cell[cell]


def process_fold_cell(fold: int, cell: str, overwrite: bool):
    val_chroms = FOLDS[fold]["val"]
    test_chroms = FOLDS[fold]["test"]
    precise_dir = ROOT / "results" / f"CMP_precisetad_F{fold}_{cell}_seed{SEED}"
    ptads_dir = ROOT / "results" / f"CMP_ptads_F{fold}_{cell}_seed{SEED}"
    precise_ok, precise_reason = validate_tabular_run(
        precise_dir, root=ROOT, method="precisetad", fold=fold, cell=cell,
        seed=SEED, split=FOLDS[fold],
        freeze_digest=os.environ.get("EPIINSULA_FREEZE_SHA256"),
    )
    ptads_ok, ptads_reason = validate_tabular_run(
        ptads_dir, root=ROOT, method="ptads", fold=fold, cell=cell,
        seed=SEED, split=FOLDS[fold],
        freeze_digest=os.environ.get("EPIINSULA_FREEZE_SHA256"),
    )
    done = precise_ok and ptads_ok
    if done and not overwrite:
        print(f"[skip] fold{fold} {cell} already complete", flush=True)
        pp = json.loads((precise_dir / "summary.json").read_text())["test"][
            "per_cell_pearson"
        ][cell]
        tp = json.loads((ptads_dir / "summary.json").read_text())["test"][
            "per_cell_pearson"
        ][cell]
        return {"precisetad": pp, "ptads": tp}
    if (precise_dir.exists() or ptads_dir.exists()) and not overwrite:
        print(
            f"[recompute-invalid] fold{fold} {cell}: "
            f"precisetad={precise_reason}; ptads={ptads_reason}",
            flush=True,
        )

    t0 = time.time()
    print(f"[load] fold{fold} {cell} building datasets ...", flush=True)
    data = _featurize_fold(cell, val_chroms, test_chroms)
    print(
        f"[load] fold{fold} {cell} n_train={len(data['ytr'])} "
        f"n_val={len(data['yva'])} n_test={len(data['yte'])} "
        f"in {time.time() - t0:.0f}s",
        flush=True,
    )

    sub = _train_subsample(len(data["ytr"]), seed=1000 + fold)
    Xtr_fit = data["Xtr"] if sub is None else data["Xtr"][sub]
    ytr_fit = data["ytr"] if sub is None else data["ytr"][sub]

    # ---- shared RandomForest (native learner of both methods) ----
    t_rf = time.time()
    rf_best, rf_trials = _fit_rf_grid(Xtr_fit, ytr_fit, data["Xva"], data["yva"])
    rf_va = rf_best["model"].predict(data["Xva"])
    rf_te = rf_best["model"].predict(data["Xte"])
    print(
        f"[rf]   fold{fold} {cell} best={rf_best['params']} "
        f"val={rf_best['val_pearson']:.4f} in {time.time() - t_rf:.0f}s",
        flush=True,
    )

    # ---- LASSO (second native learner of pTADS) ----
    t_la = time.time()
    lasso_best, lasso_trials = _fit_lasso_grid(
        Xtr_fit, ytr_fit, data["Xva"], data["yva"]
    )
    lasso_va = lasso_best["model"].predict(data["Xva"])
    lasso_te = lasso_best["model"].predict(data["Xte"])
    print(
        f"[lasso] fold{fold} {cell} alpha={lasso_best['alpha']} "
        f"val={lasso_best['val_pearson']:.4f} in {time.time() - t_la:.0f}s",
        flush=True,
    )

    prov = _run_provenance(cell, fold)
    train_subsampled = sub is not None
    n_train_fit = int(len(ytr_fit))

    # ---- preciseTAD arm: RandomForest only ----
    precise_sel = {
        "arm": "random_forest",
        "rf_selected": rf_best["params"],
        "rf_val_pearson": rf_best["val_pearson"],
        "rf_grid": rf_trials,
        "train_subsampled": train_subsampled,
        "n_train_fit": n_train_fit,
        "train_cap": TRAIN_CAP,
    }
    pdir, p_precise = _write_arm(
        "precisetad", cell, fold, val_chroms, test_chroms, data, rf_te,
        precise_sel, prov, time.time() - t0,
    )

    # ---- pTADS arm: RandomForest + LASSO convex blend ----
    blend_w, blend_val = _select_blend(rf_va, lasso_va, data["yva"])
    ptads_te = blend_w * rf_te + (1.0 - blend_w) * lasso_te
    ptads_sel = {
        "arm": "random_forest_plus_lasso",
        "rf_selected": rf_best["params"],
        "rf_val_pearson": rf_best["val_pearson"],
        "lasso_alpha": lasso_best["alpha"],
        "lasso_val_pearson": lasso_best["val_pearson"],
        "lasso_grid": lasso_trials,
        "blend_weight_rf": blend_w,
        "blend_val_pearson": blend_val,
        "train_subsampled": train_subsampled,
        "n_train_fit": n_train_fit,
        "train_cap": TRAIN_CAP,
    }
    tdir, p_ptads = _write_arm(
        "ptads", cell, fold, val_chroms, test_chroms, data, ptads_te,
        ptads_sel, prov, time.time() - t0,
    )

    print(
        f"[done] fold{fold} {cell} precisetad={p_precise:.4f} ptads={p_ptads:.4f} "
        f"(blend_w_rf={blend_w}) total={time.time() - t0:.0f}s",
        flush=True,
    )
    del data
    return {"precisetad": p_precise, "ptads": p_ptads}


def aggregate_and_report():
    """Pool per-cell OOF Pearson across the five folds for each arm."""
    report = {
        "seed": SEED,
        "freeze_manifest_sha256": os.environ.get("EPIINSULA_FREEZE_SHA256"),
        "arms": {},
    }
    for arm in ("precisetad", "ptads"):
        report["arms"][arm] = {}
        for cell in CELLS:
            preds, ys = [], []
            fold_vals = {}
            for fold in FOLDS:
                d = ROOT / "results" / f"CMP_{arm}_F{fold}_{cell}_seed{SEED}"
                npz = d / "test_predictions.npz"
                summ = d / "summary.json"
                valid, reason = validate_tabular_run(
                    d, root=ROOT, method=arm, fold=fold, cell=cell, seed=SEED,
                    split=FOLDS[fold],
                    freeze_digest=os.environ.get("EPIINSULA_FREEZE_SHA256"),
                )
                if not valid:
                    raise RuntimeError(
                        f"cannot aggregate invalid {arm}/F{fold}/{cell}/seed{SEED}: {reason}"
                    )
                with np.load(npz, allow_pickle=False) as z:
                    preds.append(np.asarray(z["pred_std"], np.float64))
                    ys.append(np.asarray(z["y_std"], np.float64))
                fold_vals[f"F{fold}"] = json.loads(summ.read_text())["test"][
                    "per_cell_pearson"
                ][cell]
            pooled = (
                _pearson(np.concatenate(preds), np.concatenate(ys)) if preds else None
            )
            finite = [v for v in fold_vals.values() if v is not None]
            report["arms"][arm][cell] = {
                "oof_pooled_pearson": pooled,
                "mean_of_fold_pearson": (
                    float(np.mean(finite)) if finite else None
                ),
                "per_fold_pearson": fold_vals,
            }
    out = ROOT / f"results/CMP_rf_arms_summary_seed{SEED}.json"
    out.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False))
    return report, out


def incomplete_outputs() -> list[str]:
    missing = []
    digest = os.environ.get("EPIINSULA_FREEZE_SHA256")
    for arm in ("precisetad", "ptads"):
        for fold in FOLDS:
            for cell in CELLS:
                out_dir = ROOT / "results" / f"CMP_{arm}_F{fold}_{cell}_seed{SEED}"
                valid, reason = validate_tabular_run(
                    out_dir, root=ROOT, method=arm, fold=fold, cell=cell,
                    seed=SEED, split=FOLDS[fold], freeze_digest=digest,
                )
                if not valid:
                    missing.append(f"{arm}/F{fold}/{cell}: {reason}")
    return missing


def main() -> int:
    ap = argparse.ArgumentParser()
    # Declared global before any reference so the argparse default and the
    # downstream _fit_rf_grid / _fit_lasso_grid / _write_arm all see the same
    # seed (random_state and CMP_*_seed{SEED} tag) for this run.
    global SEED
    ap.add_argument(
        "--folds", nargs="+", type=int, choices=sorted(FOLDS), default=sorted(FOLDS)
    )
    ap.add_argument("--cells", nargs="+", choices=list(CELLS), default=list(CELLS))
    ap.add_argument("--seed", type=int, default=SEED,
                    help="RF/LASSO random_state and output-tag seed (default 42); "
                         "pass 13/99 to build the 3-seed clean comparison.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--freeze-manifest", type=Path, default=FREEZE)
    args = ap.parse_args()
    SEED = args.seed

    freeze_path = (
        args.freeze_manifest
        if args.freeze_manifest.is_absolute()
        else ROOT / args.freeze_manifest
    )
    freeze_digest = verify_freeze(freeze_path)
    os.environ["EPIINSULA_FREEZE_SHA256"] = freeze_digest
    os.environ["EPIINSULA_REQUIRE_FROZEN_SCALERS"] = "1"

    n_dirs = 0
    if not args.report_only:
        for fold in args.folds:
            for cell in args.cells:
                verify_freeze(freeze_path, verify_input_hashes=False)
                process_fold_cell(fold, cell, args.overwrite)
                verify_freeze(freeze_path, verify_input_hashes=False)
                n_dirs += 2

    incomplete = incomplete_outputs()
    if incomplete:
        verify_freeze(freeze_path)
        if args.report_only:
            raise RuntimeError(
                f"cannot report: {len(incomplete)} required outputs are missing or invalid; "
                f"first: {incomplete[0]}"
            )
        print(
            f"selected tasks complete; aggregate deferred until all 40 arm/fold/cell "
            f"outputs validate ({len(incomplete)} pending)",
            flush=True,
        )
        return 0

    report, out = aggregate_and_report()
    verify_freeze(freeze_path)
    print(f"\n==== OOF pooled test Pearson (seed{SEED}) ====", flush=True)
    header = f"{'arm':11s} {'cell':9s} {'oof_pooled':>11s} {'mean_folds':>11s}"
    print(header, flush=True)
    for arm in ("precisetad", "ptads"):
        for cell in CELLS:
            r = report["arms"][arm][cell]
            op = r["oof_pooled_pearson"]
            mf = r["mean_of_fold_pearson"]
            print(
                f"{arm:11s} {cell:9s} "
                f"{('%.4f' % op) if op is not None else 'NA':>11s} "
                f"{('%.4f' % mf) if mf is not None else 'NA':>11s}",
                flush=True,
            )
    n_existing = len(
        list((ROOT / "results").glob(f"CMP_precisetad_F*_*_seed{SEED}"))
    ) + len(
        list((ROOT / "results").glob(f"CMP_ptads_F*_*_seed{SEED}"))
    )
    print(f"\nsummary written: {out}", flush=True)
    print(f"output directories present: {n_existing}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
