"""Event (TAD-boundary) pipeline for the EpiInsula revision -- R5.

Boundaries = local minima of the insulation-score track. The SAME extractor
(src.deepis_direct.boundary.call_boundaries: prominence-based local minima within
contiguous 10 kb runs) and the SAME greedy tolerance matcher are applied to the
main model AND every learned baseline, so the comparison is extraction-identical.

Protocol (Fable R5):
  - detection prominence selected on VALIDATION (chr8) only, per predictor;
  - matching tolerance reported at multiple values (F1-vs-tolerance sensitivity);
  - precision / recall / F1 on the test chromosomes;
  - a precision-recall curve (prominence swept) per predictor.

Predictors: main CNN (seed 42 checkpoint, val+test recomputed via the validated
boundary._predict), Ridge-CTCF (B1), Ridge-6track (B2), XGBoost-6track (B3), each
using its OWN saved val+test predicted-IS track. The floor predictors are
deliberately EXCLUDED from boundary calling and this is stated: `mean` is
constant (no minima) and `persistence` copies the true neighbouring IS, which
would trivially reproduce boundaries using ground-truth information not
available at inference.

Run:  PYTHONPATH=. python3 -m src.deepis_direct.event_eval
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.deepis_direct.boundary import (
    _f1_over_chroms, _load_model, _predict, BIN_BP,
)
from src.deepis_direct.data import (
    DataConfig,
    fit_y_standardizer,
    input_scaling_from_record,
    input_source_from_record,
)

ROOT = Path("/home/coder/DeepIS_v8")
RES = ROOT / "results/deepis_direct"
OUT = RES / "revision"
OUT.mkdir(parents=True, exist_ok=True)

CELLS = ("h1hesc", "gm12878", "imr90", "k562")
PROM_GRID_SELECT = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]         # val selection (matches boundary.py)
PROM_GRID_PR = [0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8]  # PR curve sweep
TOL_BINS = (1, 2, 3, 5)                                     # 10/20/30/50 kb
BASELINE_KEYS = {
    "ridge_ctcf": "b1_ridge_ctcf_pred",
    "ridge_6track": "b2_ridge_all_pred",
    "xgboost_6track": "b3_xgboost_pred",
}


def _select_prominence(val: dict) -> tuple[float, float]:
    best_p, best_f1 = PROM_GRID_SELECT[0], -1.0
    for prom in PROM_GRID_SELECT:
        _, _, f1, _, _ = _f1_over_chroms(val, prom, BIN_BP)
        if f1 > best_f1:
            best_f1, best_p = f1, prom
    return best_p, best_f1


def _evaluate_predictor(val: dict, test: dict) -> dict:
    prom, val_f1 = _select_prominence(val)
    by_tol = {}
    for tb in TOL_BINS:
        prec, rec, f1, n_true, n_pred = _f1_over_chroms(test, prom, tb * BIN_BP)
        by_tol[f"tol_{tb * 10}kb"] = {"precision": prec, "recall": rec, "f1": f1,
                                      "n_true": n_true, "n_pred": n_pred}
    pr_curve = []
    for p in PROM_GRID_PR:
        prec, rec, f1, n_true, n_pred = _f1_over_chroms(test, p, BIN_BP)  # tol 10kb
        pr_curve.append({"prominence": p, "precision": prec, "recall": rec, "f1": f1,
                         "n_pred": n_pred})
    return {"selected_prominence": prom, "val_f1": val_f1,
            "test_by_tolerance": by_tol, "pr_curve_tol10kb": pr_curve}


def _model_tracks(cell: str, seed: int = 42):
    run = RES / f"FINAL_{cell}_seed{seed}"
    summary = json.loads((run / "summary.json").read_text())
    dc = summary["data_config"]
    config = DataConfig(
        cells=(cell,), variant=dc.get("variant", "unified"),
        input_scaling=input_scaling_from_record(dc),
        input_source=input_source_from_record(dc),
        val_chroms=tuple(dc["val_chroms"]) if dc.get("val_chroms") else None,
        test_chroms=tuple(dc["test_chroms"]) if dc.get("test_chroms") else None,
    )
    standardizer = fit_y_standardizer(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(run, device)
    chk = int(dc.get("coarse_half_kb", 250))
    val = _predict(model, cell, "val", config, standardizer, device, chk)
    test = _predict(model, cell, "test", config, standardizer, device, chk)
    return val, test


def _baseline_tracks(cell: str, key: str):
    z = np.load(RES / "baselines_chr10_16_20" / f"{cell}_test_preds.npz")
    val = {"pred": z[f"{key}_val"].astype(np.float64), "y": z["y_val"].astype(np.float64),
           "chrom": z["chrom_val"].astype(np.int64), "pos": z["pos_val"].astype(np.int64)}
    test = {"pred": z[key].astype(np.float64), "y": z["y"].astype(np.float64),
            "chrom": z["chrom"].astype(np.int64), "pos": z["pos"].astype(np.int64)}
    return val, test


def main() -> int:
    out = {"protocol": {
        "extractor": "local minima of IS via scipy find_peaks on -IS within contiguous 10kb runs (src.deepis_direct.boundary.call_boundaries)",
        "prominence_selection": "validation chr8 only, grid " + str(PROM_GRID_SELECT),
        "matcher": "greedy nearest within tolerance (boundary._match)",
        "tolerances_kb": [t * 10 for t in TOL_BINS],
        "model": "FINAL_{cell}_seed42 checkpoint, val+test recomputed",
        "floor_excluded": "mean (constant, no minima) and persistence (copies true neighbour IS -> uses ground truth unavailable at inference) are excluded from boundary calling by design",
    }, "cells": {}}
    for cell in CELLS:
        print(f"[event] {cell}: model inference (val+test)...", flush=True)
        mval, mtest = _model_tracks(cell)
        entry = {"main": _evaluate_predictor(mval, mtest)}
        for name, key in BASELINE_KEYS.items():
            bval, btest = _baseline_tracks(cell, key)
            entry[name] = _evaluate_predictor(bval, btest)
        out["cells"][cell] = entry
        m = entry["main"]["test_by_tolerance"]["tol_10kb"]
        x = entry["xgboost_6track"]["test_by_tolerance"]["tol_10kb"]
        print(f"  {cell:9s} model F1={m['f1']:.3f} (P={m['precision']:.3f} R={m['recall']:.3f}, prom={entry['main']['selected_prominence']})"
              f"  xgb F1={x['f1']:.3f}", flush=True)
    (OUT / "event_eval.json").write_text(json.dumps(out, indent=2))
    print(f"[written] {OUT}/event_eval.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
