"""Fig 4 (method interpretability) attribution computation.

For each cell line we use the clean out-of-fold checkpoints (CLEAN_OOF_F*_{cell}_seed42):
the five folds tile all 22 autosomes exactly once, so pooling the five held-out test
sets gives a genome-wide, held-out attribution estimate (no locus is ever scored by a
model that trained on it).

Panels produced downstream:
  4A  per-track relative importance (gradient x input, |attribution|), 6 tracks x 4 cells
  4B  spatial attribution vs distance from window centre (long-range context usage)
  4C  per-track occlusion dPearson (set one track to its training median = 0 in the
      standardized input space; inference-time occlusion, NOT retraining -- annotated)
  4D  CTCF / RAD21 attribution at loci that coincide with independently annotated
      (Hi-C, 4DN) domain boundaries vs non-boundary loci (descriptive association)

Primary seed = 42; error bars downstream are +-1 SEM across the five held-out folds.
Writes figures/main_v3/fig4_data.json. No training, no fabrication.

Run: PYTHONPATH="$EPIINSULA_ROOT" python3 \
     scripts/deepis_direct/figures_v3/fig4_attribution.py
"""
from __future__ import annotations

import os

import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr

from src.deepis_direct.boundary import _load_model, _crop_center
from src.deepis_direct.data import DataConfig, fit_y_standardizer, load_cell_split, EPI_NAMES

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[3]))
CELLS = ("h1hesc", "gm12878", "imr90", "k562")
SEED = 42
N_FOLDS = 5
SUBSAMPLE_PER_FOLD = 4000          # loci for the gradient x input pass (4A/4B/4D)
GRAD_BATCH = 64                    # small batch to share the GPU
FWD_BATCH = 128                    # inference-only occlusion pass
BOUNDARY_TOL_BP = 10_000           # a locus "is" a boundary if within one 10 kb bin
DIST_BIN_KB = 25                   # 4B distance bins
MAX_DIST_KB = 700                  # window half-width

# 4DN Hi-C insulation-boundary annotation per cell (independent of the model).
BOUNDARY_BED = {
    "h1hesc": "4DNFIEKE967M",
    "gm12878": "4DNFII786ZNB",
    "imr90": "4DNFIMNT2VYL",
    "k562": "4DNFI4EFYN3Q",
}
CTCF_IDX = EPI_NAMES.index("CTCF")
RAD21_IDX = EPI_NAMES.index("RAD21")
ATAC_IDX = EPI_NAMES.index("ATAC-seq")


def load_boundary_centers(cell: str) -> dict[int, np.ndarray]:
    """chrom_id -> sorted array of 4DN boundary interval centres (bp). chrom_id c = chr(c+1)."""
    path = ROOT / "data/raw/boundaries_4dn" / f"{BOUNDARY_BED[cell]}.bed.gz"
    by_chrom: dict[int, list[float]] = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or not parts[0].startswith("chr"):
                continue
            name = parts[0][3:]
            if not name.isdigit():
                continue                       # autosomes only (chrX/chrY excluded)
            cid = int(name) - 1                # chr1 -> chrom_id 0
            center = (int(parts[1]) + int(parts[2])) / 2.0
            by_chrom.setdefault(cid, []).append(center)
    return {c: np.sort(np.asarray(v)) for c, v in by_chrom.items()}


def label_boundary(chrom: np.ndarray, pos: np.ndarray, centers: dict[int, np.ndarray]) -> np.ndarray:
    """True where a locus centre lies within BOUNDARY_TOL_BP of a 4DN boundary centre."""
    bin_center = pos.astype(np.float64) + 5000.0     # 10 kb bin centre
    out = np.zeros(pos.shape[0], dtype=bool)
    for cid in np.unique(chrom):
        arr = centers.get(int(cid))
        if arr is None or arr.size == 0:
            continue
        m = chrom == cid
        p = bin_center[m]
        idx = np.searchsorted(arr, p)
        idx = np.clip(idx, 0, arr.size - 1)
        d_hi = np.abs(arr[idx] - p)
        idx_lo = np.clip(idx - 1, 0, arr.size - 1)
        d_lo = np.abs(arr[idx_lo] - p)
        out[np.nonzero(m)[0]] = np.minimum(d_hi, d_lo) <= BOUNDARY_TOL_BP
    return out


def run_cell(cell: str, device: torch.device) -> dict:
    centers = load_boundary_centers(cell)
    dist_edges = np.arange(0, MAX_DIST_KB + DIST_BIN_KB, DIST_BIN_KB)
    n_dbins = len(dist_edges) - 1

    track_imp_folds: list[list[float]] = []
    occl_dp_folds: list[list[float]] = []
    base_pearson_folds: list[float] = []
    dist_prof_folds: list[list[float]] = []
    ctcf_b, ctcf_nb, rad_b, rad_nb, atac_b, atac_nb = [], [], [], [], [], []
    nb_frac_folds: list[float] = []

    for fold in range(N_FOLDS):
        run = ROOT / f"results/deepis_direct/CLEAN_OOF_F{fold}_{cell}_seed{SEED}"
        dc = json.loads((run / "summary.json").read_text())["data_config"]
        cfg = DataConfig(cells=(cell,), variant=dc["variant"],
                         input_scaling=dc["input_scaling"], input_source=dc["input_source"],
                         val_chroms=tuple(dc["val_chroms"]), test_chroms=tuple(dc["test_chroms"]))
        chk = int(dc["coarse_half_kb"])
        t0 = time.time()
        part = load_cell_split(cell, "test", cfg)
        x = _crop_center(part["x"], chk).astype(np.float32)     # (n, 6, 1400)
        y = part["y"].astype(np.float64)
        chrom = part["chrom"].astype(np.int64)
        pos = part["pos"].astype(np.int64)
        n, C, L = x.shape
        model = _load_model(run, device); model.eval()

        # ---- 4C: baseline + per-track occlusion dPearson on the FULL held-out test set ----
        def predict(xin: np.ndarray) -> np.ndarray:
            out = np.empty(xin.shape[0])
            with torch.inference_mode():
                for s in range(0, xin.shape[0], FWD_BATCH):
                    xb = torch.from_numpy(xin[s:s + FWD_BATCH]).to(device)
                    out[s:s + FWD_BATCH] = model(xb).float().cpu().numpy()
            return out
        p0 = predict(x)
        r0 = float(pearsonr(p0, y)[0])
        base_pearson_folds.append(r0)
        dp = []
        for c in range(C):
            xo = x.copy(); xo[:, c, :] = 0.0                    # occlude to training median (0)
            dp.append(r0 - float(pearsonr(predict(xo), y)[0]))
        occl_dp_folds.append(dp)

        # ---- gradient x input on a subsample (shared by 4A / 4B / 4D) ----
        rng = np.random.default_rng(fold)
        sel = rng.choice(n, size=min(SUBSAMPLE_PER_FOLD, n), replace=False)
        xs, chrom_s, pos_s = x[sel], chrom[sel], pos[sel]
        sal_track = np.zeros(C)
        sal_pos = np.zeros(L)
        per_locus_track = np.zeros((xs.shape[0], C))
        for s in range(0, xs.shape[0], GRAD_BATCH):
            xb = torch.from_numpy(xs[s:s + GRAD_BATCH]).to(device)
            xb.requires_grad_(True)
            with torch.enable_grad():
                grad = torch.autograd.grad(model(xb).sum(), xb)[0]
            sal = (grad * xb).detach().abs().cpu().numpy()      # (b, 6, 1400)
            per_track = sal.sum(axis=2)                          # (b, 6)
            per_locus_track[s:s + xb.shape[0]] = per_track
            sal_track += per_track.sum(axis=0)
            sal_pos += sal.sum(axis=1).sum(axis=0)

        track_norm = (sal_track / sal_track.sum()).tolist()
        track_imp_folds.append(track_norm)

        # 4B: fold per-position importance onto |distance from centre| (kb)
        center = L // 2
        dist_kb = np.abs(np.arange(L) - center)                 # 1 kb bins
        pos_mean = sal_pos / xs.shape[0]
        prof = []
        for i in range(n_dbins):
            m = (dist_kb >= dist_edges[i]) & (dist_kb < dist_edges[i + 1])
            prof.append(float(pos_mean[m].mean()) if m.any() else 0.0)
        prof = np.asarray(prof)
        dist_prof_folds.append((prof / prof.sum()).tolist())

        # 4D: CTCF / RAD21 / ATAC attribution at boundary vs non-boundary loci
        is_b = label_boundary(chrom_s, pos_s, centers)
        nb_frac_folds.append(float(is_b.mean()))
        if is_b.any() and (~is_b).any():
            ctcf_b.append(float(per_locus_track[is_b, CTCF_IDX].mean()))
            ctcf_nb.append(float(per_locus_track[~is_b, CTCF_IDX].mean()))
            rad_b.append(float(per_locus_track[is_b, RAD21_IDX].mean()))
            rad_nb.append(float(per_locus_track[~is_b, RAD21_IDX].mean()))
            atac_b.append(float(per_locus_track[is_b, ATAC_IDX].mean()))
            atac_nb.append(float(per_locus_track[~is_b, ATAC_IDX].mean()))

        print(f"  [{cell} F{fold}] n={n} base_r={r0:.4f} "
              f"top_occl={EPI_NAMES[int(np.argmax(dp))]}({max(dp):+.3f}) "
              f"boundary_frac={is_b.mean():.3f} ({time.time()-t0:.0f}s)", flush=True)

    return {
        "track_importance_per_fold": track_imp_folds,
        "occlusion_dpearson_per_fold": occl_dp_folds,
        "baseline_pearson_per_fold": base_pearson_folds,
        "distance_profile_per_fold": dist_prof_folds,
        "distance_bin_lo_kb": dist_edges[:-1].tolist(),
        "boundary_4dn": {
            "ctcf_boundary_per_fold": ctcf_b, "ctcf_nonboundary_per_fold": ctcf_nb,
            "rad21_boundary_per_fold": rad_b, "rad21_nonboundary_per_fold": rad_nb,
            "atac_boundary_per_fold": atac_b, "atac_nonboundary_per_fold": atac_nb,
            "boundary_frac_per_fold": nb_frac_folds,
        },
    }


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} seed={SEED} folds={N_FOLDS} subsample/fold={SUBSAMPLE_PER_FOLD}")
    out = {
        "meta": {
            "method": "gradient x input |attribution| (4A/4B/4D); inference-time occlusion-to-median dPearson (4C)",
            "seed": SEED, "n_folds": N_FOLDS, "subsample_per_fold": SUBSAMPLE_PER_FOLD,
            "occlusion_note": "one track set to its training-set median (0 in standardized input space); NOT a retrained ablation",
            "boundary_note": f"4DN Hi-C insulation boundaries; locus labelled boundary if within {BOUNDARY_TOL_BP} bp of an annotated boundary centre",
            "track_names": list(EPI_NAMES),
            "folds_cover_all_autosomes": True,
        },
        "cells": {},
    }
    dest = ROOT / "figures/main_v3/fig4_data.json"
    for cell in CELLS:
        print(f"[cell] {cell}", flush=True)
        try:
            out["cells"][cell] = run_cell(cell, device)
        except Exception as e:  # noqa: BLE001 - keep partial progress, don't lose completed cells
            print(f"[cell] {cell} FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        dest.write_text(json.dumps(out, indent=2))  # incremental save after each cell
        print(f"[saved] {dest} ({len(out['cells'])}/{len(CELLS)} cells)", flush=True)
    if not out["cells"]:
        print("[error] no cell completed", flush=True)
        return 1
    print(f"[written] {dest}")

    # console summary
    done = [c for c in CELLS if c in out["cells"]]
    print("\n=== per-track relative importance (grad x input, mean across folds) ===")
    print("track      " + "  ".join(f"{c:>8s}" for c in done))
    imp = {c: np.mean(out["cells"][c]["track_importance_per_fold"], axis=0) for c in done}
    for i, name in enumerate(EPI_NAMES):
        print(f"{name:10s} " + "  ".join(f"{imp[c][i]:8.3f}" for c in done))
    print("\n=== occlusion dPearson (mean across folds) ===")
    occ = {c: np.mean(out["cells"][c]["occlusion_dpearson_per_fold"], axis=0) for c in done}
    for i, name in enumerate(EPI_NAMES):
        print(f"{name:10s} " + "  ".join(f"{occ[c][i]:+8.3f}" for c in done))
    print("\n=== 4D boundary vs non-boundary attribution (pooled folds, mean) ===")
    for c in done:
        b = out["cells"][c]["boundary_4dn"]
        print(f"{c:8s} CTCF b/nb={np.mean(b['ctcf_boundary_per_fold']):.3f}/{np.mean(b['ctcf_nonboundary_per_fold']):.3f}"
              f"  RAD21 b/nb={np.mean(b['rad21_boundary_per_fold']):.3f}/{np.mean(b['rad21_nonboundary_per_fold']):.3f}"
              f"  bfrac={np.mean(b['boundary_frac_per_fold']):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
