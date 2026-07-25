"""Shallow per-cell baselines for EpiInsula.

Honest "must-beat" baselines so the deep model's Pearson is read as a gain over
simple methods, not an isolated number. Strictly within-cell (no transfer):
features are windowed summaries of the six epigenomic tracks; targets are the
cell's own insulation score.

  B0  constant (train-mean)            -> quantifies target variance / null floor
  B1  Ridge on CTCF-only features      -> how far the CTCF track alone goes
  B2  Ridge on all six tracks          -> linear sufficiency of the six tracks
  B3  XGBoost on all six tracks        -> strongest shallow (nonlinear) baseline

Ridge alpha is selected on validation; XGBoost early-stops on validation. Test
is touched once per method.
"""
from __future__ import annotations

import os

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge

from src.deepis_direct.data import DataConfig, load_cell_split

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
CHROM_NAME = {i: f"chr{i + 1}" for i in range(22)} | {22: "chrX"}
# featurize() stacks 6 per-channel feature groups; CTCF is input channel index 1.
_FEATURE_GROUPS = 6
CTCF_COLUMNS = [1 + 6 * g for g in range(_FEATURE_GROUPS)]


def featurize(x: np.ndarray) -> np.ndarray:
    """(n, 6, 500) -> (n, 36) windowed summary features per channel."""
    center = x.shape[2] // 2
    groups = [
        x.mean(axis=2),
        x.max(axis=2),
        x.std(axis=2),
        x[:, :, center],
        x[:, :, center - 25 : center + 25].mean(axis=2),
        x[:, :, center - 100 : center + 100].mean(axis=2),
    ]
    return np.concatenate(groups, axis=1).astype(np.float32)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(pearsonr(a, b)[0])


def _per_chrom(pred: np.ndarray, y: np.ndarray, chrom: np.ndarray) -> dict:
    out = {"overall": _pearson(pred, y)}
    for c in np.unique(chrom):
        m = chrom == c
        out[CHROM_NAME.get(int(c), str(int(c)))] = _pearson(pred[m], y[m])
    return out


def run_baselines(cell: str, config: DataConfig | None = None) -> dict:
    config = config or DataConfig(cells=(cell,))
    tr = load_cell_split(cell, "train", config)
    va = load_cell_split(cell, "val", config)
    te = load_cell_split(cell, "test", config)
    Xtr, Xva, Xte = featurize(tr["x"]), featurize(va["x"]), featurize(te["x"])
    ytr, yva, yte = tr["y"], va["y"], te["y"]
    chrom_te = te["chrom"]

    mu = Xtr.mean(0)
    sd = Xtr.std(0) + 1e-8
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd

    results: dict[str, dict] = {}

    # B0 constant
    const = np.full_like(yte, float(ytr.mean()))
    results["B0_constant"] = {"overall": _pearson(const, yte)}

    # B1 Ridge on CTCF-only columns; B2 Ridge on all columns (alpha chosen on val)
    for name, cols in (("B1_ridge_ctcf", CTCF_COLUMNS), ("B2_ridge_all", slice(None))):
        best_alpha, best_val = None, -np.inf
        for alpha in (0.1, 1.0, 10.0, 100.0):
            model = Ridge(alpha=alpha).fit(Xtr[:, cols], ytr)
            v = _pearson(model.predict(Xva[:, cols]), yva)
            if v > best_val:
                best_val, best_alpha = v, alpha
        model = Ridge(alpha=best_alpha).fit(Xtr[:, cols], ytr)
        block = _per_chrom(model.predict(Xte[:, cols]), yte, chrom_te)
        block["alpha"] = best_alpha
        results[name] = block

    # B3 XGBoost on all features (early-stopped on val)
    try:
        import xgboost as xgb

        dtr = xgb.DMatrix(Xtr, label=ytr)
        dva = xgb.DMatrix(Xva, label=yva)
        dte = xgb.DMatrix(Xte)
        params = {
            "max_depth": 6,
            "eta": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
        }
        booster = xgb.train(
            params,
            dtr,
            num_boost_round=500,
            evals=[(dva, "val")],
            early_stopping_rounds=30,
            verbose_eval=False,
        )
        results["B3_xgboost"] = _per_chrom(booster.predict(dte), yte, chrom_te)
    except Exception as exc:  # pragma: no cover
        results["B3_xgboost"] = {"error": str(exc)}

    return {"cell": cell, "baselines": results}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/deepis_direct/baselines"
    )
    args = parser.parse_args()
    report = run_baselines(args.cell)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.cell}.json").write_text(json.dumps(report, indent=2))
    for name, block in report["baselines"].items():
        overall = block.get("overall", float("nan"))
        print(f"{args.cell:9s} {name:16s} overall Pearson={overall:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
