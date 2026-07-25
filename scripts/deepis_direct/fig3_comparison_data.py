#!/usr/bin/env python3
"""Fig3 eight-method comparison (EpiInsula + CT-TADB/preciseTAD/pTADS + MLP/SimpleCNN/
XGBoost/Ridge) — aggregate clean-OOF predictions and produce the per-panel numeric
tables consumed by the R figure script. NOTE: panel B boundaries use the MEASURED-IS
self-reference set (measured_is_boundaries), NOT an external annotation.

Design (honest, identical protocol across all eight methods):
  * Clean 5-fold outer OOF: for every cell we concatenate the five held-out
    folds (F0..F4). Their test chromosomes are disjoint and cover every autosome
    (chrX/chrY excluded), so the concatenation is one leakage-free OOF prediction
    per locus.
  * Every method, EpiInsula and all seven controls, is trained at seeds
    42/13/99. Panel A reports the SEEDWISE mean: pooled OOF Pearson computed per
    seed, then averaged (the manuscript's primary estimand); the 3-seed
    prediction-average is kept as a secondary quantity. Panel B calls boundaries
    on the 3-seed prediction-average. Ridge is deterministic, so its three seed
    slots are identical. The calibration is stated in every output.

Panels
  A  Pooled OOF Pearson (pred vs measured IS) per method x cell.
  B  Boundary-event detection vs the measured-insulation self-reference boundary set: local-minima
     calling on each method's OOF IS track (scipy find_peaks on -IS within
     contiguous 10 kb runs, identical to src/deepis_direct/boundary.call_boundaries),
     matched at +/-10 kb. F1 at each method's own best prominence (same six-value
     grid for all methods) and a threshold-free average precision (AP) that ranks
     all called minima by prominence. Both use the same measured-insulation ground truth.
  C  Paired EpiInsula(3-seed) - method Delta-Pearson with gap-aware,
     chromosome-stratified block-bootstrap 95% CI on the shared loci
     (src.deepis_direct.genomic_resampling, identical to the frozen baseline
     analysis).

Outputs: results/deepis_direct/fig3/*.csv + fig3_comparison_data.json
Run:  PYTHONPATH=. python3 scripts/deepis_direct/fig3_comparison_data.py
"""
from __future__ import annotations

import os

import gzip
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from sklearn.metrics import average_precision_score

from src.deepis_direct.genomic_resampling import (
    block_diagnostics,
    bootstrap_pearson,
    chromosome_stratified_draws,
    make_gap_aware_blocks,
)

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
RES = ROOT / "results/deepis_direct"
OUT = RES / "fig3"
OUT.mkdir(parents=True, exist_ok=True)

CELLS = ("h1hesc", "gm12878", "imr90", "k562")
CELL_DISPLAY = {"h1hesc": "H1-hESC", "gm12878": "GM12878",
                "imr90": "IMR-90", "k562": "K562"}
FOLDS = (0, 1, 2, 3, 4)
SEEDS = (42, 13, 99)

# Display method name -> npz sub-directory template. Every deep control is
# 3-seed (42/13/99), prediction-averaged exactly like EpiInsula -- NOT seed42
# only. Epiphany/deepTAD (native Hi-C/2D methods) and Ridge(CTCF) (single-track
# input ablation, not a method) are excluded from the main comparison.
CMP_METHODS = {
    "CT-TADB": "CMP_ct_tadb",
    "preciseTAD": "CMP_precisetad",
    "pTADS": "CMP_ptads",
    "MLP": "CMP_mlp",
    "SimpleCNN": "CMP_simplecnn",
}
# Shallow controls: key in classical_ml_3seed/fold{f}_{cell}.npz. Ridge is
# deterministic (B2_ridge_all); XGBoost is the 3-seed average of B3_xgboost_seed*.
BASELINE_METHODS = {
    "Ridge": "B2_ridge_all",
    "XGBoost": "_xgb3seed",
}

# Figure grouping: ours vs published TAD/IS methods vs generic ML baselines.
METHOD_GROUP = {
    "EpiInsula": "ours",
    "CT-TADB": "published",
    "preciseTAD": "published", "pTADS": "published",
    "MLP": "baseline", "SimpleCNN": "baseline",
    "XGBoost": "baseline", "Ridge": "baseline",
}
METHOD_ORDER = ["EpiInsula", "CT-TADB", "pTADS", "preciseTAD",
                "MLP", "SimpleCNN", "XGBoost", "Ridge"]

BIN_BP = 10_000
# Boundary comparison is self-consistent and insulation-based: the TAD-boundary
# reference is called from the MEASURED insulation score itself (local minima of
# the z-standardised measured IS; measured_is_boundaries), and each method's
# predicted-IS boundaries are scored against it under the IDENTICAL caller. A hit
# is counted within MATCH_TOL_BP of a reference boundary; because reference and
# prediction share the same 10 kb bin grid and the same caller, the tolerance is
# +/-10 kb (one bin), applied identically to all eight methods. This is a
# reproduction/self-consistency metric of the measured-IS boundary structure --
# NOT an external annotation. BIN_BP (10 kb) is the bin-adjacency unit.
MATCH_TOL_BP = 10_000
REF_PROM_ALL = 0.10       # prominence for the measured-IS reference boundary set
REF_PROM_STRONG = 0.25    # higher-prominence (stronger) measured-IS boundaries
PROMINENCE_GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
N_BOOT = 2_000
BLOCK_BINS = (50, 100, 200)


# --------------------------------------------------------------------------- #
# Loading / OOF assembly
# --------------------------------------------------------------------------- #
def _cmp_fold_perseed(subdir_tpl: str, fold: int, cell: str):
    """(base, {seed: pred}) for a CMP control; every seed aligned to a common order."""
    per = {}
    base = None
    for s in SEEDS:
        z = np.load(RES / f"{subdir_tpl}_F{fold}_{cell}_seed{s}/test_predictions.npz")
        if base is None:
            base = {"y": z["y_raw"].astype(np.float64),
                    "pos": z["pos"].astype(np.int64),
                    "chrom": z["chrom"].astype(np.int64)}
        else:
            assert (np.array_equal(z["pos"].astype(np.int64), base["pos"])
                    and np.array_equal(z["chrom"].astype(np.int64), base["chrom"])), \
                f"{subdir_tpl} F{fold} {cell} seed{s} loci differ"
        per[s] = z["pred_std"].astype(np.float64)
    return base, per


def _load_clean_fold(fold: int, cell: str, seed: int) -> dict:
    z = np.load(RES / f"CLEAN_OOF_F{fold}_{cell}_seed{seed}/test_predictions.npz")
    return {"pred": z["pred_std"].astype(np.float64), "y": z["y_raw"].astype(np.float64),
            "pos": z["pos"].astype(np.int64), "chrom": z["chrom"].astype(np.int64)}


def _baseline_fold_perseed(fold: int, cell: str, key: str):
    """(base, {seed: pred}) for Ridge/XGBoost from classical_ml_3seed. Bin order is
    byte-for-byte identical to CLEAN_OOF per fold (verified: chrom order equal,
    corr(y)=1.0), so alignment is by index. Ridge is deterministic (same pred for
    every seed, sd=0); XGBoost carries one prediction per seed."""
    z = np.load(RES / f"classical_ml_3seed/fold{fold}_{cell}.npz", allow_pickle=True)
    base = {"y": z["y_te"].astype(np.float64), "chrom": z["chrom_te"].astype(np.int64)}
    if key == "_xgb3seed":
        per = {s: z[f"B3_xgboost_seed{s}"].astype(np.float64) for s in SEEDS}
    else:
        p = z[key].astype(np.float64)
        per = {s: p for s in SEEDS}
    return base, per


def assemble_cell(cell: str) -> dict:
    """One aligned OOF matrix per cell. Returns y/pos/chrom/fold plus, for every
    method, BOTH a 3-seed prediction-average column (``preds``, used for the
    boundary track in panel B) and the three per-seed columns (``preds_seed``,
    used for panel A mean+-sd and panel C per-seed paired bootstrap)."""
    anchor_pos, anchor_chrom, anchor_y, fold_ids = [], [], [], []
    seed_cols = {}  # method -> {seed -> [per-fold arrays]}

    def add(method, seed, arr):
        seed_cols.setdefault(method, {s: [] for s in SEEDS})[seed].append(arr)

    for f in FOLDS:
        base = _load_clean_fold(f, cell, 42)
        anchor_pos.append(base["pos"]); anchor_chrom.append(base["chrom"])
        anchor_y.append(base["y"]); fold_ids.append(np.full(len(base["pos"]), f, np.int64))
        # EpiInsula per seed
        for s in SEEDS:
            g = _load_clean_fold(f, cell, s)
            assert np.array_equal(g["pos"], base["pos"]) and np.array_equal(g["chrom"], base["chrom"])
            add("EpiInsula", s, g["pred"])
        # published + generic-DL CMP controls per seed
        for disp, tpl in CMP_METHODS.items():
            b2, per = _cmp_fold_perseed(tpl, f, cell)
            assert np.array_equal(b2["pos"], base["pos"]) and np.array_equal(b2["chrom"], base["chrom"]), \
                f"{disp} fold{f} {cell} misaligned"
            for s in SEEDS:
                add(disp, s, per[s])
        # Ridge / XGBoost per seed (classical_ml_3seed; index-aligned to CLEAN_OOF)
        for disp, key in BASELINE_METHODS.items():
            b3, per = _baseline_fold_perseed(f, cell, key)
            assert np.array_equal(b3["chrom"], base["chrom"]), f"{disp} fold{f} {cell} chrom order differ"
            assert np.corrcoef(b3["y"], base["y"])[0, 1] > 0.9999, f"{disp} fold{f} {cell} target mismatch"
            for s in SEEDS:
                add(disp, s, per[s])

    pos = np.concatenate(anchor_pos); chrom = np.concatenate(anchor_chrom)
    y = np.concatenate(anchor_y); fold_id = np.concatenate(fold_ids)

    preds_seed, preds = {}, {}
    for method, per in seed_cols.items():
        preds_seed[method] = {s: np.concatenate(per[s]) for s in SEEDS}
        preds[method] = np.mean([preds_seed[method][s] for s in SEEDS], axis=0)

    return {"pos": pos, "chrom": chrom, "y": y, "fold": fold_id,
            "preds": preds, "preds_seed": preds_seed}


# --------------------------------------------------------------------------- #
# Panel A — pooled OOF Pearson (+ mean-of-folds sanity check)
# --------------------------------------------------------------------------- #
def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def panel_a(data_by_cell: dict) -> tuple[list[dict], list[dict]]:
    """Headline metric = per-seed pooled OOF Pearson, reported as mean +- sd over
    the three seeds (matches the frozen main-comparison convention). The 3-seed
    prediction-average (ensemble) pooled Pearson is also recorded for reference.
    fold_pearsons (seed-ensemble per fold) feed the across-cell Wilcoxon test."""
    rows, fold_rows = [], []
    for cell in CELLS:
        d = data_by_cell[cell]
        for method in d["preds"]:
            per_seed = [pearson(d["preds_seed"][method][s], d["y"]) for s in SEEDS]
            mean_r = float(np.mean(per_seed))
            sd_r = float(np.std(per_seed, ddof=0))
            ens_r = pearson(d["preds"][method], d["y"])
            rows.append({"cell": cell, "cell_display": CELL_DISPLAY[cell],
                         "method": method, "group": METHOD_GROUP[method],
                         "pooled_pearson": mean_r,          # headline = 3-seed mean
                         "sd_pearson": sd_r,
                         "ensemble_pearson": float(ens_r),  # prediction-average, reference
                         "per_seed_pearson": [round(x, 6) for x in per_seed],
                         "n_oof": int(len(d["y"]))})
            # per-fold Pearson of the seed-ensemble track (for the Wilcoxon)
            fvals = []
            for f in FOLDS:
                m = d["fold"] == f
                fvals.append(pearson(d["preds"][method][m], d["y"][m]))
            fold_rows.append({"cell": cell, "method": method,
                              "mean_of_folds_pearson": float(np.mean(fvals)),
                              "fold_pearsons": [round(x, 6) for x in fvals]})
    return rows, fold_rows


# --------------------------------------------------------------------------- #
# Panel B — boundary-event F1 / AP vs the measured-insulation self-reference boundary set
# --------------------------------------------------------------------------- #
def call_local_minima(values: np.ndarray, positions: np.ndarray, prominence: float):
    """Return (positions, prominences) of local minima within contiguous 10 kb runs.

    Identical calling geometry to src/deepis_direct/boundary.call_boundaries;
    additionally returns the scipy prominence of each minimum so a threshold-free
    ranking (AP) is available.
    """
    order = np.argsort(positions)
    v = values[order]; p = positions[order]
    out_pos: list[int] = []
    out_prom: list[float] = []
    seg_start = 0
    n = len(p)
    for i in range(1, n + 1):
        if i == n or p[i] - p[i - 1] != BIN_BP:
            seg = v[seg_start:i]
            if len(seg) >= 3:
                peaks, props = find_peaks(-seg, prominence=prominence)
                seg_pos = p[seg_start:i]
                out_pos.extend(seg_pos[peaks].tolist())
                out_prom.extend(props["prominences"].tolist())
            seg_start = i
    order2 = np.argsort(out_pos)
    return np.asarray(out_pos, dtype=np.int64)[order2], np.asarray(out_prom, dtype=np.float64)[order2]


def measured_is_boundaries(d: dict) -> dict:
    """TAD-boundary reference called from the MEASURED insulation score itself:
    local minima of the z-standardised measured IS, per autosome, returned as
    {chrom_id: {'all':[pos...], 'strong':[pos...]}}. Predicted-IS boundaries are
    scored against this under the identical caller (self-consistent, IS-based).
    This is the boundary structure of the measured IS, NOT an external annotation."""
    y = d["y"].astype(np.float64)
    yz = (y - y.mean()) / (y.std() + 1e-12)   # same z scale as the model's pred_std
    chrom, pos = d["chrom"], d["pos"]
    out: dict[int, dict] = {}
    for cid in np.unique(chrom):
        m = chrom == cid
        ba, _ = call_local_minima(yz[m], pos[m], REF_PROM_ALL)
        bs, _ = call_local_minima(yz[m], pos[m], REF_PROM_STRONG)
        out[int(cid)] = {"all": ba.tolist(), "strong": bs.tolist()}
    return out


def match_prf(pred_pos: np.ndarray, true_pos: np.ndarray, tol_bp: int):
    used: set[int] = set()
    tp = 0
    for t in true_pos:
        best_j, best_d = -1, tol_bp + 1
        for j, pb in enumerate(pred_pos):
            if j in used:
                continue
            d = abs(int(pb) - int(t))
            if d <= tol_bp and d < best_d:
                best_d, best_j = d, j
        if best_j >= 0:
            used.add(best_j); tp += 1
    fp = len(pred_pos) - len(used)
    fn = len(true_pos) - tp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1, tp, fp, fn


def boundary_f1_over_autosomes(pred_col, y_chrom, y_pos, true_by_chrom, key,
                               prominence, tol_bp):
    tp = fp = fn = n_pred = n_true = 0
    for cid in np.unique(y_chrom):
        m = y_chrom == cid
        pb, _ = call_local_minima(pred_col[m], y_pos[m], prominence)
        tb = np.asarray(true_by_chrom.get(int(cid), {}).get(key, []), dtype=np.int64)
        n_pred += len(pb); n_true += len(tb)
        _, _, _, a, b, d = match_prf(pb, tb, tol_bp)
        tp += a; fp += b; fn += d
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1,
            "n_pred": n_pred, "n_true": n_true}


def boundary_ap_over_autosomes(pred_col, y_chrom, y_pos, true_by_chrom, key, tol_bp):
    """Threshold-free AP: all local minima (prominence>=0) ranked by prominence,
    labelled by whether they match a measured-insulation boundary within tolerance."""
    scores, labels = [], []
    for cid in np.unique(y_chrom):
        m = y_chrom == cid
        pb, pr = call_local_minima(pred_col[m], y_pos[m], prominence=0.0)
        tb = np.asarray(true_by_chrom.get(int(cid), {}).get(key, []), dtype=np.int64)
        for pos_i, s_i in zip(pb, pr):
            hit = bool(tb.size and np.min(np.abs(tb - pos_i)) <= tol_bp)
            scores.append(s_i); labels.append(int(hit))
    if not labels or sum(labels) in (0, len(labels)):
        return float("nan")
    return float(average_precision_score(labels, scores))


def panel_b(data_by_cell: dict) -> list[dict]:
    rows = []
    for cell in CELLS:
        d = data_by_cell[cell]
        true_by_chrom = measured_is_boundaries(d)   # reference = measured-IS TAD boundaries
        n_true_all = int(sum(len(v["all"]) for v in true_by_chrom.values()))
        n_true_strong = int(sum(len(v["strong"]) for v in true_by_chrom.values()))
        for method in METHOD_ORDER:
            pred = d["preds"][method]
            # F1 vs measured-IS boundaries, each method's own best prominence (same grid)
            best = {"f1": -1.0}
            for prom in PROMINENCE_GRID:
                r = boundary_f1_over_autosomes(pred, d["chrom"], d["pos"],
                                               true_by_chrom, "all", prom, MATCH_TOL_BP)
                if r["f1"] > best["f1"]:
                    best = {**r, "prominence": prom}
            ap_all = boundary_ap_over_autosomes(pred, d["chrom"], d["pos"],
                                                true_by_chrom, "all", MATCH_TOL_BP)
            ap_strong = boundary_ap_over_autosomes(pred, d["chrom"], d["pos"],
                                                   true_by_chrom, "strong", MATCH_TOL_BP)
            rows.append({
                "cell": cell, "cell_display": CELL_DISPLAY[cell], "method": method,
                "f1": best["f1"], "precision": best["precision"], "recall": best["recall"],
                "selected_prominence": best["prominence"],
                "n_pred_boundaries": best["n_pred"], "n_true_boundaries_all": n_true_all,
                "n_true_boundaries_strong": n_true_strong,
                "ap_all": ap_all, "ap_strong": ap_strong,
            })
    return rows


# --------------------------------------------------------------------------- #
# Significance helpers
# --------------------------------------------------------------------------- #
def _bh_fdr(pvals) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (order-preserving)."""
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * n / (rank + 1))
        adj[i] = prev
    return adj


def _stars(padj: float, delta: float) -> str:
    if delta <= 0:
        return "ns"
    if padj < 1e-3:
        return "***"
    if padj < 1e-2:
        return "**"
    if padj < 5e-2:
        return "*"
    return "ns"


def overall_wilcoxon(fold_rows: list[dict]) -> dict:
    """Across-cell paired Wilcoxon signed-rank per method: EpiInsula vs method
    over the 20 (cell x fold) per-fold OOF Pearson values -- a distribution-free
    overall test complementing the per-cell block-bootstrap."""
    from scipy.stats import wilcoxon
    by = {(r["cell"], r["method"]): r["fold_pearsons"] for r in fold_rows}
    out = {}
    for method in METHOD_ORDER:
        if method == "EpiInsula":
            continue
        diffs = []
        for cell in CELLS:
            ei = by[(cell, "EpiInsula")]
            ot = by[(cell, method)]
            diffs.extend([a - b for a, b in zip(ei, ot)])
        diffs = np.asarray(diffs, float)
        try:
            W, pw = wilcoxon(diffs, alternative="greater")
        except ValueError:
            W, pw = float("nan"), float("nan")
        out[method] = {"n_pairs": int(len(diffs)),
                       "n_epiinsula_wins": int(np.sum(diffs > 0)),
                       "mean_gain": round(float(np.mean(diffs)), 4),
                       "wilcoxon_stat": float(W), "p_one_sided": float(pw)}
    return out


# --------------------------------------------------------------------------- #
# Panel C — paired EpiInsula(3-seed) - method Delta-Pearson + block-bootstrap CI
# --------------------------------------------------------------------------- #
def panel_c(data_by_cell: dict) -> list[dict]:
    """Per-seed-averaged paired advantage. For every bootstrap resample the paired
    Pearson gain is computed per seed and averaged over the three seeds, so both the
    point estimate and the CI stay on the per-seed-mean convention used in panel A."""
    rows = []
    for cell in CELLS:
        d = data_by_cell[cell]
        y = d["y"]
        ei_seed = d["preds_seed"]["EpiInsula"]
        # Build blocks/draws ONCE per scale; precompute EpiInsula per-seed bootstrap.
        block_sets = {}
        ei_boot = {}
        for bb in BLOCK_BINS:
            blocks = make_gap_aware_blocks(d["chrom"], d["pos"], block_bins=bb)
            draws = chromosome_stratified_draws(blocks, N_BOOT, seed=40_000 + bb)
            block_sets[bb] = (blocks, draws)
            ei_boot[bb] = {s: bootstrap_pearson(ei_seed[s], y, blocks, draws) for s in SEEDS}
        for method in METHOD_ORDER:
            if method == "EpiInsula":
                continue
            oth_seed = d["preds_seed"][method]
            delta = float(np.mean([pearson(ei_seed[s], y) - pearson(oth_seed[s], y)
                                   for s in SEEDS]))
            ci_by_scale = {}
            lo_all, hi_all, p_all = [], [], []
            for bb, (blocks, draws) in block_sets.items():
                # seed-averaged bootstrapped gain distribution
                diff = np.mean([ei_boot[bb][s] - bootstrap_pearson(oth_seed[s], y, blocks, draws)
                                for s in SEEDS], axis=0)
                lo, hi = np.percentile(diff, [2.5, 97.5])
                ci_by_scale[bb] = [float(lo), float(hi)]
                lo_all.append(float(lo)); hi_all.append(float(hi))
                p_all.append(float(np.mean(diff <= 0.0)))
            rows.append({
                "cell": cell, "cell_display": CELL_DISPLAY[cell], "method": method,
                "group": METHOD_GROUP[method],
                "delta_pearson": delta,
                "ci_low": float(min(lo_all)), "ci_high": float(max(hi_all)),
                "ci_by_block_bins": ci_by_scale,
                # most conservative one-sided p across block scales (P(delta<=0))
                "p_boot": float(max(p_all)),
                "excludes_zero": bool(min(lo_all) > 0),
            })
    # BH-FDR over all (cell x method) tests
    padj = _bh_fdr([r["p_boot"] for r in rows])
    for r, pa in zip(rows, padj):
        r["p_bh_fdr"] = float(pa)
        r["significance"] = _stars(pa, r["delta_pearson"])
    return rows


def main() -> int:
    print("[fig3] assembling per-cell OOF matrices ...")
    data_by_cell = {cell: assemble_cell(cell) for cell in CELLS}
    for cell in CELLS:
        d = data_by_cell[cell]
        print(f"  {cell}: n_oof={len(d['y'])}  autosomes={sorted(set(d['chrom'].tolist()))[:3]}..."
              f"{sorted(set(d['chrom'].tolist()))[-2:]}  methods={len(d['preds'])}")

    a_rows, fold_rows = panel_a(data_by_cell)
    print("[fig3] panel A done")
    b_rows = panel_b(data_by_cell)
    print("[fig3] panel B done")
    c_rows = panel_c(data_by_cell)
    print("[fig3] panel C done")
    wilcox = overall_wilcoxon(fold_rows)
    print("[fig3] overall Wilcoxon done")

    # ---- write CSVs ----
    def write_csv(path, rows, cols):
        lines = [",".join(cols)]
        for r in rows:
            lines.append(",".join(str(r.get(c, "")) for c in cols))
        Path(path).write_text("\n".join(lines) + "\n")

    write_csv(OUT / "panelA_pearson.csv", a_rows,
              ["cell", "cell_display", "method", "group", "pooled_pearson", "n_oof"])
    write_csv(OUT / "panelB_boundary.csv", b_rows,
              ["cell", "cell_display", "method", "f1", "precision", "recall",
               "selected_prominence", "n_pred_boundaries", "n_true_boundaries_all",
               "n_true_boundaries_strong", "ap_all", "ap_strong"])
    write_csv(OUT / "panelC_delta.csv", c_rows,
              ["cell", "cell_display", "method", "group", "delta_pearson", "ci_low",
               "ci_high", "p_boot", "p_bh_fdr", "significance", "excludes_zero"])

    payload = {
        "calibration": "All methods trained at seeds 42/13/99. Panel A = seedwise "
                       "mean of per-seed pooled Pearson; panel B = boundaries called on "
                       "the 3-seed prediction-average; "
                       "Ridge is deterministic. Clean 5-fold outer OOF, full autosomes "
                       "(chrX/chrY excluded). Eight methods: EpiInsula (ours) vs three "
                       "published TAD/IS methods (CT-TADB, preciseTAD, pTADS) vs four "
                       "generic ML baselines (MLP, SimpleCNN, XGBoost, Ridge).",
        "method_group": METHOD_GROUP,
        "panelA_pooled_pearson": a_rows,
        "panelA_mean_of_folds": fold_rows,
        "panelB_boundary_f1_ap": b_rows,
        "panelC_delta_pearson_ci": c_rows,
        "overall_wilcoxon_cellxfold": wilcox,
        "protocol": {
            "panelA": "Pooled OOF Pearson(pred, measured IS) over all held-out autosomes.",
            "panelB": "Self-consistent, insulation-based TAD-boundary reproduction. TAD "
                      "boundaries are called from the MEASURED insulation score itself "
                      "(local minima of the z-standardised measured IS, prominence " +
                      str(REF_PROM_ALL) + ") and used as the reference; each method's "
                      "predicted-IS boundaries (scipy find_peaks on -IS within contiguous "
                      "10 kb runs, each method's own best prominence over grid " +
                      str(PROMINENCE_GRID) + ") are matched to that reference within +/-" +
                      str(MATCH_TOL_BP // 1000) + " kb (one bin; identical caller and bin grid "
                      "for reference and predictions). This measures reproduction of the "
                      "measured-IS boundary structure and is not an external annotation. AP is "
                      "threshold-free (all minima ranked by prominence).",
            "panelC": "EpiInsula - method Delta-Pearson on shared loci (both 3-seed) with "
                      "gap-aware, chromosome-stratified block bootstrap (block_bins " +
                      str(BLOCK_BINS) + ", N_BOOT " + str(N_BOOT) + "); CI = union across "
                      "block scales; one-sided p = P(delta<=0), most conservative across "
                      "scales; BH-FDR over all cell x method tests; stars ***<1e-3 **<1e-2 *<5e-2.",
            "overall": "across-cell paired Wilcoxon signed-rank per method over 20 (cell x "
                       "fold) per-fold OOF Pearson pairs, EpiInsula vs method, one-sided.",
        },
    }
    (OUT / "fig3_comparison_data.json").write_text(json.dumps(payload, indent=2))
    print(f"[fig3] wrote {OUT}/fig3_comparison_data.json and 3 CSVs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
