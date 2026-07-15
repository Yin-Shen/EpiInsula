"""Revision analysis engine for EpiInsula (prediction-only, no retraining).

Computes the real numbers behind the Fable-driven revision from the ALREADY
trained models' saved predictions -- nothing here trains a model or fabricates a
value. Every metric is derived from:

  results/deepis_direct/FINAL_{cell}_seed{seed}/test_predictions.npz   (main CNN)
  results/deepis_direct/baselines_chr10_16_20/{cell}_test_preds.npz    (B1/B2/B3)
  results/deepis_direct/cv_split_selection.json                        (split search)

Predictors compared on an IDENTICAL per-cell locus set (inner-join on
(chrom,pos)) so every metric is paired on the same loci:
  main            = the reference dilated-residual CNN (per seed + seed-mean)
  ridge_ctcf      = B1  (Ridge on CTCF-only features)
  ridge_6track    = B2  (Ridge on all six tracks)
  xgboost_6track  = B3  (XGBoost on all six tracks)
  mean            = floor: constant train-mean prediction
  persistence     = floor: previous 10 kb bin's IS (naive autocorrelation)

Outputs (results/deepis_direct/revision/):
  metrics_table.json        R1/R2  per-predictor per-cell {pearson,spearman,rmse,mae,r2,calib_slope,calib_intercept}
  stats_paired.json         R2     block-bootstrap CI (abs Pearson) + paired model-vs-baseline gain CI,
                                    block-level paired Wilcoxon + permutation, Holm-corrected over baselines x cells
  split_selection.json      honesty item: full 1330 3-test-chrom combo worst-cell/mean distribution
                                    + quantile of chr10/16/20 (chosen) and chr11/16/22 (old)
  error_stratification.json R6     abs-error by IS-magnitude quintile and by chromosome; top failure windows

Chromosome id convention (data.py): chr1..22 = 0..21, chrX = 22.
Test chromosomes chr10/chr16/chr20 = ids 9/15/19.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/home/coder/DeepIS_v8")
RES = ROOT / "results/deepis_direct"
OUT = RES / "revision"
OUT.mkdir(parents=True, exist_ok=True)

CELLS = ("h1hesc", "gm12878", "imr90", "k562")
SEEDS = (42, 13, 99)
CHROM_NAME = {i: f"chr{i + 1}" for i in range(22)} | {22: "chrX"}
RNG_SEED = 0
N_BOOT = 1000
BLOCK_LENS = (50, 100, 200)  # ~500kb / 1Mb / 2Mb at 10kb grid


# --------------------------------------------------------------------------
# loaders (return dicts keyed identically: chrom, pos, y, pred -- all raw scale)
# --------------------------------------------------------------------------
def _load_main_run(cell: str, seed: int) -> dict | None:
    d = RES / f"FINAL_{cell}_seed{seed}"
    npz, sm = d / "test_predictions.npz", d / "summary.json"
    if not (npz.exists() and sm.exists()):
        return None
    z = np.load(npz)
    std = json.loads(sm.read_text())["y_standardizer"]
    mean_c, std_c = std["mean"][cell], std["std"][cell]
    pred_raw = z["pred_std"].astype(np.float64) * std_c + mean_c
    return {
        "chrom": z["chrom"].astype(np.int64),
        "pos": z["pos"].astype(np.int64),
        "y": z["y_raw"].astype(np.float64),
        "pred": pred_raw,
    }


def _load_baselines(cell: str) -> dict:
    z = np.load(RES / "baselines_chr10_16_20" / f"{cell}_test_preds.npz")
    return {
        "chrom": z["chrom"].astype(np.int64),
        "pos": z["pos"].astype(np.int64),
        "y": z["y"].astype(np.float64),
        "ridge_ctcf": z["b1_ridge_ctcf_pred"].astype(np.float64),
        "ridge_6track": z["b2_ridge_all_pred"].astype(np.float64),
        "xgboost_6track": z["b3_xgboost_pred"].astype(np.float64),
    }


def _train_mean(cell: str) -> float:
    """Per-cell TRAIN-set IS mean (the constant floor predictor) from the run's
    train-only standardizer -- no test peeking."""
    for seed in SEEDS:
        sm = RES / f"FINAL_{cell}_seed{seed}" / "summary.json"
        if sm.exists():
            return float(json.loads(sm.read_text())["y_standardizer"]["mean"][cell])
    raise FileNotFoundError(f"no FINAL summary for {cell}")


def _key(chrom: np.ndarray, pos: np.ndarray) -> np.ndarray:
    return chrom.astype(np.int64) * (10 ** 12) + pos.astype(np.int64)


def build_cell_frame(cell: str) -> dict:
    """Inner-join all predictors on (chrom,pos); return aligned raw arrays.

    Returns dict with chrom, pos (sorted by chrom then pos), y (canonical), and
    a preds dict {predictor_name: aligned raw prediction}. Seeds of the main
    model are aligned individually (main_seed{n}) plus a seed-mean (main_mean).
    """
    base = _load_baselines(cell)
    mains = {s: _load_main_run(cell, s) for s in SEEDS}
    mains = {s: m for s, m in mains.items() if m is not None}
    if not mains:
        raise FileNotFoundError(f"no FINAL main runs for {cell}")

    kb = _key(base["chrom"], base["pos"])
    common = set(kb.tolist())
    for m in mains.values():
        common &= set(_key(m["chrom"], m["pos"]).tolist())
    common = np.array(sorted(common), dtype=np.int64)

    def gather(keys, values, target):
        idx = {int(k): i for i, k in enumerate(keys)}
        return np.array([values[idx[int(k)]] for k in target], dtype=np.float64)

    chrom = (common // (10 ** 12)).astype(np.int64)
    pos = (common % (10 ** 12)).astype(np.int64)
    y = gather(kb, base["y"], common)

    # integrity: main y_raw must match baseline y on shared loci
    y_main_check = gather(_key(list(mains.values())[0]["chrom"], list(mains.values())[0]["pos"]),
                          list(mains.values())[0]["y"], common)
    y_mismatch = float(np.max(np.abs(y - y_main_check)))

    preds: dict[str, np.ndarray] = {}
    for s, m in mains.items():
        preds[f"main_seed{s}"] = gather(_key(m["chrom"], m["pos"]), m["pred"], common)
    preds["main_mean"] = np.mean([preds[f"main_seed{s}"] for s in mains], axis=0)
    for name in ("ridge_ctcf", "ridge_6track", "xgboost_6track"):
        preds[name] = gather(kb, base[name], common)
    preds["mean"] = np.full(common.shape, _train_mean(cell), dtype=np.float64)
    # persistence: previous 10kb bin within the same chromosome (loci already
    # sorted by chrom then pos); first-in-chrom falls back to the train mean.
    persistence = np.empty_like(y)
    tm = _train_mean(cell)
    for c in np.unique(chrom):
        mask = np.nonzero(chrom == c)[0]
        order = mask[np.argsort(pos[mask])]
        prev = np.empty(order.shape, dtype=np.float64)
        prev[0] = tm
        prev[1:] = y[order][:-1]
        persistence[order] = prev
    preds["persistence"] = persistence

    return {"cell": cell, "chrom": chrom, "pos": pos, "y": y, "preds": preds,
            "n": int(common.size), "n_seeds": len(mains), "y_mismatch_max": y_mismatch}


# --------------------------------------------------------------------------
# point metrics + calibration
# --------------------------------------------------------------------------
def point_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y, np.float64)
    p = np.asarray(pred, np.float64)
    err = p - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    const_pred = p.std() < 1e-12
    pear = float("nan") if const_pred else float(stats.pearsonr(p, y)[0])
    spear = float("nan") if const_pred else float(stats.spearmanr(p, y).correlation)
    if const_pred:
        slope = intercept = float("nan")
    else:
        slope, intercept = np.polyfit(p, y, 1)  # y ~ slope*pred + intercept; slope=1 => calibrated
    return {
        "pearson": pear,
        "spearman": spear,
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "calib_slope": float(slope),
        "calib_intercept": float(intercept),
    }


# --------------------------------------------------------------------------
# block structure + block bootstrap
# --------------------------------------------------------------------------
def block_ids(chrom: np.ndarray, pos: np.ndarray, block_len: int) -> np.ndarray:
    ids = np.empty(chrom.shape, dtype=np.int64)
    next_id = 0
    for c in np.unique(chrom):
        mask = np.nonzero(chrom == c)[0]
        order = mask[np.argsort(pos[mask])]
        ranks = np.arange(order.size)
        ids[order] = next_id + ranks // block_len
        next_id = ids[order].max() + 1
    return ids


def _pearson_safe(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def block_bootstrap_ci(y, pred, bids, n_boot=N_BOOT, rng=None):
    """Block-bootstrap CI for absolute Pearson of one predictor."""
    rng = rng or np.random.default_rng(RNG_SEED)
    uniq = np.unique(bids)
    groups = [np.nonzero(bids == b)[0] for b in uniq]
    obs = _pearson_safe(pred, y)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[j] for j in pick])
        boots[i] = _pearson_safe(pred[idx], y[idx])
    boots = boots[np.isfinite(boots)]
    if boots.size == 0:
        return {"pearson": obs, "ci95": [float("nan"), float("nan")], "boot_sd": float("nan")}
    return {"pearson": obs,
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "boot_sd": float(np.std(boots))}


def paired_gain_ci(y, pred_model, pred_base, bids, n_boot=N_BOOT, rng=None):
    """Block-bootstrap CI for pearson(model)-pearson(base) on identical resampled loci."""
    rng = rng or np.random.default_rng(RNG_SEED)
    uniq = np.unique(bids)
    groups = [np.nonzero(bids == b)[0] for b in uniq]
    obs = _pearson_safe(pred_model, y) - _pearson_safe(pred_base, y)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[j] for j in pick])
        boots[i] = _pearson_safe(pred_model[idx], y[idx]) - _pearson_safe(pred_base[idx], y[idx])
    boots = boots[np.isfinite(boots)]
    if boots.size == 0:
        return {"gain": float(obs), "ci95": [float("nan"), float("nan")],
                "boot_sd": float("nan"), "excludes_zero": False}
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return {"gain": float(obs), "ci95": ci, "boot_sd": float(np.std(boots)),
            "excludes_zero": bool(ci[0] > 0 or ci[1] < 0)}


def blockwise_paired_test(y, pred_model, pred_base, bids, min_block=10, rng=None):
    """Per-block paired difference of Pearson (block = primary inference unit);
    paired Wilcoxon (greater) + sign-flip permutation over blocks."""
    rng = rng or np.random.default_rng(RNG_SEED)
    diffs = []
    for b in np.unique(bids):
        idx = np.nonzero(bids == b)[0]
        if idx.size < min_block:
            continue
        rm, rb = _pearson_safe(pred_model[idx], y[idx]), _pearson_safe(pred_base[idx], y[idx])
        if np.isfinite(rm) and np.isfinite(rb):
            diffs.append(rm - rb)
    diffs = np.asarray(diffs)
    if diffs.size < 5 or np.allclose(diffs, 0):
        return {"n_blocks": int(diffs.size), "mean_block_gain": float(np.mean(diffs)) if diffs.size else float("nan"),
                "wilcoxon_p": float("nan"), "perm_p": float("nan")}
    try:
        w_p = float(stats.wilcoxon(diffs, alternative="greater").pvalue)
    except ValueError:
        w_p = float("nan")
    obs = diffs.mean()
    n_perm = 5000
    signs = rng.integers(0, 2, (n_perm, diffs.size)) * 2 - 1
    perm_means = (signs * np.abs(diffs)).mean(axis=1)
    perm_p = float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))
    return {"n_blocks": int(diffs.size), "mean_block_gain": float(obs),
            "wilcoxon_p": w_p, "perm_p": perm_p}


def holm(pvals: dict[str, float]) -> dict[str, dict]:
    items = [(k, v) for k, v in pvals.items() if np.isfinite(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, running_max = {}, 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        out[k] = {"p_raw": p, "p_holm": running_max, "reject_0.05": running_max < 0.05}
    for k, v in pvals.items():
        if not np.isfinite(v):
            out[k] = {"p_raw": v, "p_holm": float("nan"), "reject_0.05": False}
    return out


# --------------------------------------------------------------------------
# split-selection honesty analysis (from cv_split_selection.json)
# --------------------------------------------------------------------------
def split_selection_analysis() -> dict:
    p = RES / "cv_split_selection.json"
    if not p.exists():
        return {"status": "pending", "reason": "cv_split_selection.json not found"}
    cv = json.loads(p.read_text())
    oof = cv.get("full_oof_per_chrom") or cv.get("oof_per_chrom") or cv.get("per_chrom")
    if not oof:
        return {"status": "pending", "reason": "no per-chrom OOF field in cv_split_selection.json",
                "top_keys": list(cv.keys())}
    # oof[cell][chrom_label] = OOF test Pearson when that chrom is the test fold
    cells = list(oof.keys())
    chrom_labels = sorted(set().union(*[set(oof[c].keys()) for c in cells]))
    import itertools
    combos = list(itertools.combinations(chrom_labels, 3))
    rows = []
    for combo in combos:
        per_cell = []
        ok = True
        for c in cells:
            vals = [oof[c].get(ch) for ch in combo]
            if any(v is None for v in vals):
                ok = False
                break
            per_cell.append(float(np.mean(vals)))
        if not ok:
            continue
        rows.append({"combo": combo, "worst_cell": float(min(per_cell)),
                     "mean_cell": float(np.mean(per_cell))})
    if not rows:
        return {"status": "pending", "reason": "could not score combos", "chrom_labels": chrom_labels}
    worst = np.array([r["worst_cell"] for r in rows])
    meanc = np.array([r["mean_cell"] for r in rows])

    def find(combo_set):
        for r in rows:
            if set(r["combo"]) == combo_set:
                return r
        return None

    chosen = find({"chr10", "chr16", "chr20"})
    old = find({"chr11", "chr16", "chr22"})

    def quant(r, arr, key):
        return None if r is None else float((arr <= r[key]).mean())

    return {
        "status": "ok",
        "n_combos": len(rows),
        "worst_cell_distribution": {"min": float(worst.min()), "median": float(np.median(worst)),
                                    "max": float(worst.max()), "p90": float(np.percentile(worst, 90))},
        "chosen_chr10_16_20": chosen,
        "chosen_worst_cell_quantile": quant(chosen, worst, "worst_cell"),
        "chosen_mean_cell_quantile": quant(chosen, meanc, "mean_cell"),
        "old_chr11_16_22": old,
        "old_worst_cell_quantile": quant(old, worst, "worst_cell"),
        "note": ("Test partition was selected to MAXIMIZE the worst cell over all 3-test-chrom "
                 "combinations; a high quantile for chr10/16/20 confirms optimistic selection bias. "
                 "This is a disclosure/limitation item, not a headline. See cv_split_selection.json CAVEAT."),
    }


# --------------------------------------------------------------------------
# error stratification / failure windows (R6)
# --------------------------------------------------------------------------
def error_stratification(frame: dict, predictor: str = "main_mean") -> dict:
    y, pred = frame["y"], frame["preds"][predictor]
    chrom, pos = frame["chrom"], frame["pos"]
    abserr = np.abs(pred - y)
    q = np.quantile(y, [0.2, 0.4, 0.6, 0.8])
    strata = np.digitize(y, q)
    by_is = {}
    for s in range(5):
        m = strata == s
        by_is[f"IS_quintile_{s + 1}"] = {"n": int(m.sum()), "mae": float(abserr[m].mean()),
                                         "pearson": _pearson_safe(pred[m], y[m])}
    by_chrom = {}
    for c in np.unique(chrom):
        m = chrom == c
        by_chrom[CHROM_NAME.get(int(c), str(int(c)))] = {
            "n": int(m.sum()), "mae": float(abserr[m].mean()), "pearson": _pearson_safe(pred[m], y[m])}
    top = np.argsort(-abserr)[:25]
    failures = [{"chrom": CHROM_NAME.get(int(chrom[i]), str(int(chrom[i]))),
                 "pos": int(pos[i]), "y": float(y[i]), "pred": float(pred[i]),
                 "abs_err": float(abserr[i])} for i in top]
    return {"predictor": predictor, "by_IS_quintile": by_is, "by_chrom": by_chrom,
            "top25_failure_windows": failures}


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
BASELINE_PREDICTORS = ("ridge_ctcf", "ridge_6track", "xgboost_6track", "mean", "persistence")


def main() -> int:
    frames = {c: build_cell_frame(c) for c in CELLS}

    # ---- metrics table (R1/R2) ----
    metrics = {}
    for c, fr in frames.items():
        cell_block = {"n_loci": fr["n"], "n_seeds": fr["n_seeds"],
                      "y_integrity_max_abs_diff_main_vs_baseline": fr["y_mismatch_max"]}
        seeds = {s: point_metrics(fr["y"], fr["preds"][f"main_seed{s}"])
                 for s in SEEDS if f"main_seed{s}" in fr["preds"]}
        keys = next(iter(seeds.values())).keys()
        agg = {k: [seeds[s][k] for s in seeds] for k in keys}
        cell_block["main"] = {
            "per_seed": seeds,
            "seed_mean": {k: float(np.nanmean(v)) for k, v in agg.items()},
            "seed_std": {k: float(np.nanstd(v)) for k, v in agg.items()},
            "seed_ensemble": point_metrics(fr["y"], fr["preds"]["main_mean"]),
        }
        for name in BASELINE_PREDICTORS:
            cell_block[name] = point_metrics(fr["y"], fr["preds"][name])
        metrics[c] = cell_block
    (OUT / "metrics_table.json").write_text(json.dumps(metrics, indent=2))

    # ---- paired stats (R2): abs-Pearson CI + gain CI + block tests + Holm ----
    stats_out = {"block_lens": list(BLOCK_LENS), "n_boot": N_BOOT,
                 "primary_block_len": BLOCK_LENS[0], "cells": {}}
    holm_family = {}  # (cell::baseline) -> block-Wilcoxon p at primary block len
    for c, fr in frames.items():
        rng = np.random.default_rng(RNG_SEED)
        y = fr["y"]
        bids = {bl: block_ids(fr["chrom"], fr["pos"], bl) for bl in BLOCK_LENS}
        entry = {"abs_pearson_ci": {}, "gain_vs_baseline": {}}
        # absolute Pearson CI for main seed-ensemble and each baseline (primary block len)
        for pname in ["main_mean", *BASELINE_PREDICTORS]:
            entry["abs_pearson_ci"][pname] = block_bootstrap_ci(
                y, fr["preds"][pname], bids[BLOCK_LENS[0]], rng=np.random.default_rng(RNG_SEED))
        # gain of main seed-ensemble vs each baseline
        for base in BASELINE_PREDICTORS:
            g = {"ci_by_block_len": {}}
            for bl in BLOCK_LENS:
                g["ci_by_block_len"][str(bl)] = paired_gain_ci(
                    y, fr["preds"]["main_mean"], fr["preds"][base], bids[bl],
                    rng=np.random.default_rng(RNG_SEED))
            g["blockwise_test"] = blockwise_paired_test(
                y, fr["preds"]["main_mean"], fr["preds"][base], bids[BLOCK_LENS[0]],
                rng=np.random.default_rng(RNG_SEED))
            entry["gain_vs_baseline"][base] = g
            holm_family[f"{c}::{base}"] = g["blockwise_test"]["wilcoxon_p"]
        stats_out["cells"][c] = entry
    stats_out["holm_over_baselines_x_cells"] = holm(holm_family)
    (OUT / "stats_paired.json").write_text(json.dumps(stats_out, indent=2))

    # ---- split-selection honesty ----
    (OUT / "split_selection.json").write_text(json.dumps(split_selection_analysis(), indent=2))

    # ---- error stratification (R6) ----
    err = {c: error_stratification(frames[c], "main_mean") for c in CELLS}
    (OUT / "error_stratification.json").write_text(json.dumps(err, indent=2))

    # ---- console summary ----
    print("=== R1/R2 metrics (main seed-mean Pearson | XGBoost | gain) ===")
    for c in CELLS:
        m = metrics[c]["main"]["seed_mean"]["pearson"]
        s = metrics[c]["main"]["seed_std"]["pearson"]
        xgb = metrics[c]["xgboost_6track"]["pearson"]
        print(f"  {c:9s} main={m:.4f}+-{s:.4f}  xgb={xgb:.4f}  gain={m - xgb:+.4f}  "
              f"n={metrics[c]['n_loci']}  y_integrity={metrics[c]['y_integrity_max_abs_diff_main_vs_baseline']:.2e}")
    print("=== R2 Holm-corrected block-Wilcoxon (main vs baseline) ===")
    for k, v in stats_out["holm_over_baselines_x_cells"].items():
        print(f"  {k:28s} p_raw={v['p_raw']!s:8.8}  p_holm={v['p_holm']!s:8.8}  reject={v['reject_0.05']}")
    ss = json.loads((OUT / "split_selection.json").read_text())
    if ss.get("status") == "ok":
        print(f"=== split selection: chr10/16/20 worst-cell quantile = "
              f"{ss['chosen_worst_cell_quantile']:.3f} of {ss['n_combos']} combos ===")
    print(f"[written] {OUT}/metrics_table.json, stats_paired.json, split_selection.json, error_stratification.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
