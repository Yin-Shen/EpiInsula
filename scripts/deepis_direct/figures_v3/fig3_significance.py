#!/usr/bin/env python3
"""Fig3 main-comparison significance analysis.

For the clean 5-fold outer-CV OOF benchmark (raw pooled Pearson, 3-seed), test
whether EpiInsula (ours) significantly beats each of the seven comparison
methods, per cell line. Two complementary tests, both on the *paired* per-bin
predictions (every method is evaluated on the identical held-out OOF loci):

1. Per-(cell, method) paired block-bootstrap of the Pearson gain
   gain = pearson(EpiInsula, y) - pearson(method, y), resampling the SAME
   contiguous ~500 kb blocks for both methods (controls spatial
   autocorrelation). 95% CI + one-sided p = P(gain <= 0). BH-FDR over all
   cell x method tests.
2. Across-cell paired Wilcoxon signed-rank per method over the 20 (cell x fold)
   per-fold OOF Pearson values -- a distribution-free overall test.

Predictions (all bin-aligned, verified identical (chrom,pos) order per fold):
  EpiInsula, CT-TADB, EpiTADformer, MLP, SimpleCNN, preciseTAD, pTADS
      -> results/deepis_direct/{CLEAN_OOF,CMP_<tag>}_F{f}_{cell}_seed{s}/test_predictions.npz
  Ridge (all features), XGBoost
      -> results/deepis_direct/classical_ml_3seed/fold{f}_{cell}.npz

Writes results/deepis_direct/fig3_significance.json.
"""
from __future__ import annotations

import os

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT / "scripts" / "deepis_direct"))
from analyze_cell_specificity import _pearson, _block_pairs, BLOCK  # noqa: E402

PRED = ROOT / "results/deepis_direct"
CLASSICAL = PRED / "classical_ml_3seed"
CELLS = ["h1hesc", "gm12878", "imr90", "k562"]
LBL = {"h1hesc": "H1-hESC", "gm12878": "GM12878", "imr90": "IMR-90", "k562": "K562"}
SEEDS = [42, 13, 99]
FOLDS = list(range(5))
N_BOOT = 2000
RNG = np.random.default_rng(0)

# method label -> (source kind, tag), grouped for the figure
NEURAL = {  # 3-seed seedwise mean of CMP_<tag>/CLEAN_OOF per-fold test_predictions.npz
    "EpiInsula": "CLEAN_OOF",
    "CT-TADB": "CMP_ct_tadb",
    "MLP": "CMP_mlp",
    "SimpleCNN": "CMP_simplecnn",
    "preciseTAD": "CMP_precisetad",
    "pTADS": "CMP_ptads",
}
CLASSICAL_KEYS = {  # from classical_ml_3seed/fold{f}_{cell}.npz
    "XGBoost": "xgb",          # mean of B3_xgboost_seed{42,13,99}
    "Ridge": "B2_ridge_all",   # deterministic
}
GROUPS = {
    "ours": ["EpiInsula"],
    "published": ["CT-TADB", "preciseTAD", "pTADS"],
    "baseline": ["MLP", "SimpleCNN", "XGBoost", "Ridge"],
}
COMPETITORS = GROUPS["published"] + GROUPS["baseline"]


def _neural_fold_seedmean(tag: str, fold: int, cell: str):
    """Seed-averaged (chrom,pos,pred,y) for one fold, aligned to seed42 order."""
    base = "CLEAN_OOF_F{f}_{cell}_seed{s}" if tag == "CLEAN_OOF" \
        else tag + "_F{f}_{cell}_seed{s}"
    z0 = np.load(PRED / base.format(f=fold, cell=cell, s=SEEDS[0]) / "test_predictions.npz")
    chrom = z0["chrom"].astype(np.int64)
    pos = z0["pos"].astype(np.int64)
    y = z0["y_std"].astype(np.float64)
    acc = z0["pred_std"].astype(np.float64).copy()
    for s in SEEDS[1:]:
        z = np.load(PRED / base.format(f=fold, cell=cell, s=s) / "test_predictions.npz")
        if not (np.array_equal(chrom, z["chrom"].astype(np.int64))
                and np.array_equal(pos, z["pos"].astype(np.int64))):
            raise ValueError(f"{tag} {cell} F{fold} seed{s} loci differ")
        acc += z["pred_std"].astype(np.float64)
    return chrom, pos, acc / len(SEEDS), y


def _classical_fold(key: str, fold: int, cell: str):
    """(chrom, pred, y) for Ridge/XGBoost; bin order == neural fold order."""
    z = np.load(CLASSICAL / f"fold{fold}_{cell}.npz", allow_pickle=True)
    chrom = z["chrom_te"].astype(np.int64)
    y = z["y_te"].astype(np.float64)
    if key == "xgb":
        pred = np.mean([z[f"B3_xgboost_seed{s}"] for s in SEEDS], axis=0).astype(np.float64)
    else:
        pred = z[key].astype(np.float64)
    return chrom, pred, y


def pooled(method: str):
    """Pool 3-seed-ensemble predictions over all 5 folds -> (chrom, pred, y) per cell."""
    out = {}
    for cell in CELLS:
        chroms, preds, ys = [], [], []
        for f in FOLDS:
            if method in NEURAL:
                c, _, p, y = _neural_fold_seedmean(NEURAL[method], f, cell)
            else:
                c, p, y = _classical_fold(CLASSICAL_KEYS[method], f, cell)
            chroms.append(c); preds.append(p); ys.append(y)
        out[cell] = (np.concatenate(chroms), np.concatenate(preds), np.concatenate(ys))
    return out


def per_fold_pearson(method: str):
    """Per-(cell,fold) OOF Pearson (seed-averaged) -> dict[cell] -> list[5]."""
    out = {}
    for cell in CELLS:
        vals = []
        for f in FOLDS:
            if method in NEURAL:
                _, _, p, y = _neural_fold_seedmean(NEURAL[method], f, cell)
            else:
                _, p, y = _classical_fold(CLASSICAL_KEYS[method], f, cell)
            vals.append(_pearson(p, y))
        out[cell] = vals
    return out


def paired_block_bootstrap(pred_a, pred_b, y, chrom):
    """gain = pearson(a,y)-pearson(b,y); resample identical ~500kb blocks."""
    point = _pearson(pred_a, y) - _pearson(pred_b, y)
    blocks = _block_pairs(chrom)
    nb, nt = len(blocks), len(y)
    vals = []
    for _ in range(N_BOOT):
        pick = RNG.integers(0, nb, size=nb)
        idx = np.concatenate([blocks[k] for k in pick])[:nt]
        ga = _pearson(pred_a[idx], y[idx])
        gb = _pearson(pred_b[idx], y[idx])
        if np.isfinite(ga) and np.isfinite(gb):
            vals.append(ga - gb)
    vals = np.asarray(vals)
    return (point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)),
            float(np.mean(vals <= 0.0)))


def bh_fdr(pvals):
    """Benjamini-Hochberg adjusted p-values, order-preserving."""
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


def stars(padj, gain):
    if gain <= 0:
        return "ns"
    if padj < 1e-3:
        return "***"
    if padj < 1e-2:
        return "**"
    if padj < 5e-2:
        return "*"
    return "ns"


def main() -> int:
    print("Loading pooled 3-seed-ensemble OOF predictions ...", flush=True)
    pool = {m: pooled(m) for m in ["EpiInsula"] + COMPETITORS}
    pf = {m: per_fold_pearson(m) for m in ["EpiInsula"] + COMPETITORS}

    # ---- 1. per-(cell, competitor) paired block-bootstrap ----
    rows = []  # (cell, method, gain, lo, hi, p)
    for cell in CELLS:
        chrom, ei_pred, y = pool["EpiInsula"][cell]
        for m in COMPETITORS:
            c2, p2, y2 = pool[m][cell]
            assert np.array_equal(chrom, c2) and np.allclose(y, y2), f"{cell}/{m} misaligned"
            gain, lo, hi, p = paired_block_bootstrap(ei_pred, p2, y, chrom)
            rows.append([cell, m, gain, lo, hi, p, int(len(y))])

    padj = bh_fdr([r[5] for r in rows])

    report = {
        "design": "EpiInsula vs seven comparison methods; clean 5-fold OOF pooled raw Pearson; "
                  "per-seed pooled Pearson averaged over the three seeds.",
        "test1": f"paired block-bootstrap of Pearson gain, identical ~{BLOCK*10}kb block "
                 f"resampling, N_BOOT={N_BOOT}, 95% CI = 2.5/97.5 pct, one-sided p=P(gain<=0), "
                 "BH-FDR over all cell x method tests.",
        "groups": GROUPS,
        "block_len_bins": BLOCK, "n_boot": N_BOOT,
        "per_cell_gain": {},
    }
    print(f"\n{'cell':9s} {'method':13s} {'EpiIns':>7s} {'other':>7s} {'gain':>8s} "
          f"{'CI95':>19s} {'p':>8s} {'p_adj':>8s} sig")
    idx = 0
    for cell in CELLS:
        chrom, ei_pred, y = pool["EpiInsula"][cell]
        ei_p = _pearson(ei_pred, y)
        report["per_cell_gain"].setdefault(cell, {})
        for m in COMPETITORS:
            _, op, _ = pool[m][cell]
            other_p = _pearson(op, y)
            _c, _m, gain, lo, hi, p, n = rows[idx]
            pa = float(padj[idx]); idx += 1
            sg = stars(pa, gain)
            report["per_cell_gain"][cell][m] = {
                "epiinsula_pearson": round(ei_p, 4),
                "method_pearson": round(other_p, 4),
                "gain": round(gain, 4),
                "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
                "p_one_sided": p, "p_bh_fdr": pa,
                "excludes_zero": bool(lo > 0), "significance": sg, "n_bins": n,
            }
            print(f"{LBL[cell]:9s} {m:13s} {ei_p:7.4f} {other_p:7.4f} {gain:+8.4f} "
                  f"[{lo:+.3f},{hi:+.3f}] {p:8.2g} {pa:8.2g} {sg}")

    # ---- 2. across-cell paired Wilcoxon (cell x fold per-fold Pearson) ----
    report["test2"] = ("across-cell paired Wilcoxon signed-rank over 20 (cell x fold) per-fold "
                       "OOF Pearson pairs, EpiInsula vs each method; also sign summary.")
    report["overall_wilcoxon"] = {}
    print(f"\n{'method':13s} {'meanGain':>9s} {'n_win':>6s} {'W':>7s} {'p_wilcoxon':>11s}")
    ei_pf = pf["EpiInsula"]
    for m in COMPETITORS:
        diffs = []
        for cell in CELLS:
            for f in FOLDS:
                diffs.append(ei_pf[cell][f] - pf[m][cell][f])
        diffs = np.asarray(diffs)
        try:
            W, pw = wilcoxon(diffs, alternative="greater")
        except ValueError:
            W, pw = float("nan"), float("nan")
        n_win = int(np.sum(diffs > 0))
        report["overall_wilcoxon"][m] = {
            "n_pairs": int(len(diffs)), "n_epiinsula_wins": n_win,
            "mean_gain": round(float(np.mean(diffs)), 4),
            "wilcoxon_stat": float(W), "p_one_sided": float(pw),
        }
        print(f"{m:13s} {np.mean(diffs):+9.4f} {n_win:3d}/{len(diffs):<2d} {W:7.1f} {pw:11.3g}")

    out = PRED / "fig3_significance.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
