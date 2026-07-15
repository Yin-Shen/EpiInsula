#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import xgboost as xgb
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.split_index import effective_split_ids
from src.train.trainer import h5_channel_indices
from src.train.v6_dual_baseline import append_experiment_log
from src.utils.config import load_config, project_root, resolve_path
from src.utils.merge import deep_merge, load_yaml
from src.utils.progress import log_progress
from src.utils.seed import set_seed


def feature_block(x: np.ndarray, downsample: int) -> np.ndarray:
    center = x[:, :, x.shape[2] // 2]
    mean = x.mean(axis=2)
    std = x.std(axis=2)
    amin = x.min(axis=2)
    amax = x.max(axis=2)
    q10 = np.quantile(x, 0.10, axis=2)
    q50 = np.quantile(x, 0.50, axis=2)
    q90 = np.quantile(x, 0.90, axis=2)
    left = x[:, :, : x.shape[2] // 2].mean(axis=2)
    right = x[:, :, x.shape[2] // 2 :].mean(axis=2)
    slope = right - left
    sampled = x[:, :, ::downsample].reshape(x.shape[0], -1)
    return np.concatenate([center, mean, std, amin, amax, q10, q50, q90, left, right, slope, sampled], axis=1).astype(np.float32)


def load_split(cfg: dict[str, Any], split_name: str, max_train: int = 0) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    h5_path = resolve_path(cfg["paths"]["joint_h5"], project_root())
    split_id = int(cfg["split_ids"][split_name])
    rng = np.random.default_rng(int(cfg["training"]["seed"]))
    with h5py.File(h5_path, "r") as h5:
        split = effective_split_ids(h5, cfg)
        valid = h5["valid_mask"][:].astype(bool)
        idx = np.where((split == split_id) & valid)[0]
        if split_name == "train" and max_train > 0 and idx.size > max_train:
            idx = np.sort(rng.choice(idx, size=max_train, replace=False))
        channel_idx = h5_channel_indices(cfg, int(h5["X_fine"].shape[1]))
        fine = h5["X_fine"][idx].astype(np.float32)[:, channel_idx, :]
        coarse = h5["X_coarse"][idx].astype(np.float32)[:, channel_idx, :]
        y = h5["y"][idx].astype(np.float32)
        meta = {
            "cell_line_id": h5["cell_line_id"][idx].astype(np.int16),
            "chrom_id": h5["chrom_id"][idx].astype(np.int16),
            "sample_pos": h5["sample_pos"][idx].astype(np.int64),
        }
    x = np.concatenate([feature_block(fine, 5), feature_block(coarse, 10)], axis=1).astype(np.float32)
    return x, y, meta


def metric(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pearson = float(pearsonr(pred, y).statistic) if np.std(pred) > 0 and np.std(y) > 0 else 0.0
    spearman = float(spearmanr(pred, y).statistic) if np.std(pred) > 0 and np.std(y) > 0 else 0.0
    mse = float(np.mean((pred - y) ** 2))
    return {"pearson": pearson, "spearman": spearman, "mse": mse}


def per_chrom(pred: np.ndarray, y: np.ndarray, chrom: np.ndarray, cfg: dict[str, Any]) -> dict[str, dict[str, float]]:
    chrom_map = json.loads(resolve_path(cfg["paths"]["chrom_map"], project_root()).read_text(encoding="utf-8"))
    id_to_chrom = {int(v): k for k, v in chrom_map.items()}
    out = {}
    for cid in np.unique(chrom):
        mask = chrom == cid
        m = metric(pred[mask], y[mask])
        m["n"] = int(mask.sum())
        out[id_to_chrom[int(cid)]] = m
    return out


def fit_with_fallback(dtrain: xgb.DMatrix, dval: xgb.DMatrix, params: dict[str, Any], rounds: int) -> xgb.Booster:
    try:
        return xgb.train(params, dtrain, num_boost_round=rounds, evals=[(dval, "val")], early_stopping_rounds=80, verbose_eval=50)
    except xgb.core.XGBoostError as exc:
        if str(params.get("device", "")) != "cuda":
            raise
        log_progress(f"xgb cuda failed fallback_cpu message={exc}")
        cpu_params = dict(params)
        cpu_params["device"] = "cpu"
        return xgb.train(cpu_params, dtrain, num_boost_round=rounds, evals=[(dval, "val")], early_stopping_rounds=80, verbose_eval=50)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--phase-config", required=True)
    parser.add_argument("--rounds", type=int, default=1200)
    parser.add_argument("--max-train", type=int, default=0)
    args = parser.parse_args()
    cfg = deep_merge(load_config(args.config), load_yaml(args.phase_config))
    set_seed(int(cfg["training"]["seed"]))
    exp_id = str(cfg["experiment"]["id"]) + "_xgb"
    out_dir = ROOT / "weights" / "v8_xgb" / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_progress(f"xgb training started experiment={exp_id}")
    x_train, y_train, _ = load_split(cfg, "train", int(args.max_train))
    x_val, y_val, _ = load_split(cfg, "val")
    x_test, y_test, meta = load_split(cfg, "test_id")
    dtrain = xgb.DMatrix(x_train, label=y_train)
    dval = xgb.DMatrix(x_val, label=y_val)
    dtest = xgb.DMatrix(x_test)
    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cuda",
        "max_depth": 7,
        "eta": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "min_child_weight": 8.0,
        "lambda": 2.0,
        "alpha": 0.1,
        "seed": int(cfg["training"]["seed"]),
    }
    model = fit_with_fallback(dtrain, dval, params, int(args.rounds))
    pred = model.predict(dtest, iteration_range=(0, model.best_iteration + 1))
    metrics = {
        "overall": metric(pred, y_test),
        "per_chrom": per_chrom(pred, y_test, meta["chrom_id"], cfg),
        "best_iteration": int(model.best_iteration),
        "feature_dim": int(x_train.shape[1]),
        "train_n": int(x_train.shape[0]),
        "val_n": int(x_val.shape[0]),
        "test_n": int(x_test.shape[0]),
    }
    model_path = out_dir / "model.json"
    metrics_path = ROOT / "results" / f"{exp_id}_metrics.json"
    pred_path = ROOT / "results" / "predictions" / f"{exp_id}_test_id.npz"
    model.save_model(model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_path, pred=pred.astype(np.float32), y=y_test.astype(np.float32), **meta)
    append_experiment_log(exp_id, cfg, int(cfg["training"]["seed"]), metrics["overall"]["pearson"], None, f"xgb_summary_features best_iteration={model.best_iteration}")
    log_progress(f"xgb training completed experiment={exp_id} pearson={metrics['overall']['pearson']:.6f}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
