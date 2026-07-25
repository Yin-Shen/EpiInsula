"""Cell-specificity analysis for EpiInsula (make-or-break for the paper).

Question this answers: does the per-cell model recover the CELL-SPECIFIC part of
the insulation landscape, or could a zero-cost "consensus" baseline that just
borrows the OTHER cells' true IS match it?

Protocol (strictly within the locked +/-700 kb / M700 runs):
  1. Load the 4 cells x 3 seeds M700 test predictions (each per-cell run stores
     pred_std, y_std, y_raw, chrom, pos). Average pred_std over the 3 seeds.
  2. Inner-join the 4 cells on (chrom, pos) -> loci present in ALL 4 cells.
  3. Work in per-cell z-scored IS space (y_std, fit on train only). For each cell c,
     consensus_c(L) = mean over the other 3 cells of their true y_std at L
     (leave-one-cell-out; an oracle null that "copies" the shared landscape).
  4. Report, per cell and per test chromosome:
        model_abs     = corr(pred_c, y_c)            # model absolute skill
        consensus_abs = corr(consensus_c, y_c)       # how far "just copy others" gets
        dev_skill     = corr(pred_c - consensus_c, y_c - consensus_c)  # CELL-SPECIFIC skill
     plus high-deviation direction agreement (top-quartile |true deviation|).
  5. Block-bootstrap CI (contiguous genomic blocks, respect chrom) for dev_skill
     and for (model_abs - consensus_abs).

Outputs:
  results/deepis_direct/cell_specificity.json
  results/deepis_direct/figures/cell_specificity.{png,pdf}

This uses only already-saved predictions: no GPU, no retraining, no new data.
"""
from __future__ import annotations

import os

import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))
PRED_DIR = ROOT / "results/deepis_direct"
CELLS = ("h1hesc", "gm12878", "imr90", "k562")
SEEDS = (42, 13, 99)
TAG = "M700"
CHROM_NAME = {10: "chr11", 15: "chr16", 21: "chr22"}
BLOCK = 50          # block length in 10 kb bins (~500 kb) for block bootstrap
N_BOOT = 1000
RNG = np.random.default_rng(0)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(pearsonr(a, b)[0])


def load_cell(cell: str) -> dict[str, np.ndarray]:
    """Seed-averaged pred_std + true y_std/y_raw at matched loci for one cell."""
    chrom = pos = y_std = y_raw = None
    preds = []
    for seed in SEEDS:
        z = np.load(PRED_DIR / f"{TAG}_{cell}_seed{seed}" / "test_predictions.npz")
        if chrom is None:
            chrom, pos = z["chrom"].astype(np.int64), z["pos"].astype(np.int64)
            y_std, y_raw = z["y_std"].astype(np.float64), z["y_raw"].astype(np.float64)
        else:
            same = np.array_equal(chrom, z["chrom"].astype(np.int64)) and np.array_equal(
                pos, z["pos"].astype(np.int64)
            )
            if not same:
                raise ValueError(f"{cell} seed{seed} loci differ from seed{SEEDS[0]}")
        preds.append(z["pred_std"].astype(np.float64))
    return {"chrom": chrom, "pos": pos, "y_std": y_std, "y_raw": y_raw,
            "pred": np.mean(preds, axis=0)}


def inner_join(cells: dict[str, dict]) -> dict[str, dict]:
    """Restrict every cell to the (chrom, pos) loci present in ALL 4 cells, aligned."""
    keysets = []
    for cell in CELLS:
        d = cells[cell]
        keysets.append(set(zip(d["chrom"].tolist(), d["pos"].tolist())))
    common = set.intersection(*keysets)
    # canonical order: by (chrom, pos)
    order = sorted(common)
    order_arr = np.array(order, dtype=np.int64)  # (m, 2)
    out: dict[str, dict] = {}
    for cell in CELLS:
        d = cells[cell]
        idx = {(int(c), int(p)): i for i, (c, p) in enumerate(zip(d["chrom"], d["pos"]))}
        sel = np.array([idx[(int(c), int(p))] for c, p in order], dtype=np.int64)
        out[cell] = {
            "chrom": order_arr[:, 0],
            "pos": order_arr[:, 1],
            "y_std": d["y_std"][sel],
            "y_raw": d["y_raw"][sel],
            "pred": d["pred"][sel],
        }
    return out


def consensus_for(joined: dict[str, dict], target: str) -> np.ndarray:
    """Leave-one-cell-out mean of the OTHER cells' true z-scored IS."""
    others = [joined[c]["y_std"] for c in CELLS if c != target]
    return np.mean(others, axis=0)


def _block_pairs(chrom: np.ndarray):
    """Yield contiguous index blocks within each chromosome (already pos-sorted)."""
    blocks = []
    for ch in np.unique(chrom):
        idx = np.nonzero(chrom == ch)[0]  # joined arrays are sorted by (chrom,pos)
        for start in range(0, len(idx), BLOCK):
            blocks.append(idx[start:start + BLOCK])
    return blocks


def block_bootstrap_ci(stat_fn, chrom: np.ndarray, n_target: int):
    """Resample contiguous blocks with replacement, recompute stat, return (lo, hi)."""
    blocks = _block_pairs(chrom)
    n_blocks = len(blocks)
    vals = []
    for _ in range(N_BOOT):
        pick = RNG.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([blocks[b] for b in pick])
        idx = idx[:n_target]
        v = stat_fn(idx)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def analyze() -> dict:
    cells_raw = {c: load_cell(c) for c in CELLS}
    joined = inner_join(cells_raw)
    n_join = len(joined[CELLS[0]]["pos"])
    report: dict = {
        "tag": TAG, "n_seeds": len(SEEDS), "block_len_bins": BLOCK,
        "n_boot": N_BOOT, "n_common_loci": int(n_join),
        "scale": "per-cell z-scored IS (y_std, train-fit)",
        "cells": {},
    }
    summary_rows = []
    for cell in CELLS:
        d = joined[cell]
        chrom, y, pred = d["chrom"], d["y_std"], d["pred"]
        cons = consensus_for(joined, cell)
        true_dev = y - cons
        pred_dev = pred - cons

        def dev_stat(idx, true_dev=true_dev, pred_dev=pred_dev):
            return _pearson(pred_dev[idx], true_dev[idx])

        def gap_stat(idx, pred=pred, cons=cons, y=y):
            return _pearson(pred[idx], y[idx]) - _pearson(cons[idx], y[idx])

        all_idx = np.arange(len(y))
        model_abs = _pearson(pred, y)
        cons_abs = _pearson(cons, y)
        dev_skill = _pearson(pred_dev, true_dev)
        dev_lo, dev_hi = block_bootstrap_ci(dev_stat, chrom, len(y))
        gap_lo, gap_hi = block_bootstrap_ci(gap_stat, chrom, len(y))

        # high cell-specific-deviation loci (top quartile |true_dev|): direction recovery
        thr = np.quantile(np.abs(true_dev), 0.75)
        hi = np.abs(true_dev) >= thr
        sign_agree = float(np.mean(np.sign(pred_dev[hi]) == np.sign(true_dev[hi])))
        dev_skill_hi = _pearson(pred_dev[hi], true_dev[hi])

        per_chrom = {}
        for ch in np.unique(chrom):
            m = chrom == ch
            per_chrom[CHROM_NAME[int(ch)]] = {
                "n": int(m.sum()),
                "model_abs": _pearson(pred[m], y[m]),
                "consensus_abs": _pearson(cons[m], y[m]),
                "dev_skill": _pearson(pred_dev[m], true_dev[m]),
            }

        report["cells"][cell] = {
            "n_loci": int(len(y)),
            "model_abs": model_abs,
            "consensus_abs": cons_abs,
            "abs_gap_model_minus_consensus": model_abs - cons_abs,
            "abs_gap_ci95": [gap_lo, gap_hi],
            "dev_skill": dev_skill,
            "dev_skill_ci95": [dev_lo, dev_hi],
            "dev_skill_top25pct_absdev": dev_skill_hi,
            "sign_agreement_top25pct": sign_agree,
            "true_dev_std_over_total_std": float(true_dev.std() / y.std()),
            "per_chrom": per_chrom,
        }
        summary_rows.append(
            (cell, model_abs, cons_abs, dev_skill, dev_lo, dev_hi, sign_agree)
        )

    report["summary_rows"] = summary_rows
    return report


def make_figure(report: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = list(report["cells"].keys())
    labels = ["H1-hESC", "GM12878", "IMR-90", "K562"]
    model_abs = [report["cells"][c]["model_abs"] for c in cells]
    cons_abs = [report["cells"][c]["consensus_abs"] for c in cells]
    dev = [report["cells"][c]["dev_skill"] for c in cells]
    dev_ci = np.array([report["cells"][c]["dev_skill_ci95"] for c in cells]).T
    dev_err = np.abs(dev_ci - np.array(dev))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(cells))
    w = 0.38
    ax[0].bar(x - w / 2, cons_abs, w, label="Consensus (copy other cells)", color="#bdbdbd")
    ax[0].bar(x + w / 2, model_abs, w, label="EpiInsula", color="#3182bd")
    ax[0].set_title("(a) Absolute IS skill: consensus ≈ model\n(so absolute Pearson is NOT the story)")
    ax[0].set_ylabel("Pearson r (vs true IS)")
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels, rotation=15)
    ax[0].set_ylim(0, 1); ax[0].legend(fontsize=8)

    ax[1].bar(x, dev, 0.6, yerr=dev_err, capsize=4, color="#31a354")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_title("(b) Cell-specific deviation skill\ncorr(pred − consensus, true − consensus), 95% block-boot CI")
    ax[1].set_ylabel("Deviation Pearson r")
    ax[1].set_xticks(x); ax[1].set_xticklabels(labels, rotation=15)
    for i, v in enumerate(dev):
        ax[1].text(i, max(v, 0) + 0.02, f"{v:.2f}", ha="center", fontsize=9)

    fig.tight_layout()
    outdir = PRED_DIR / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "cell_specificity.png", dpi=200)
    fig.savefig(outdir / "cell_specificity.pdf")
    plt.close(fig)


def main() -> int:
    report = analyze()
    out = PRED_DIR / "cell_specificity.json"
    out.write_text(json.dumps(report, indent=2))

    print(f"n common loci (in all 4 cells) = {report['n_common_loci']}")
    print(f"{'cell':9s} {'model_abs':>9s} {'cons_abs':>9s} {'dev_skill':>9s} "
          f"{'dev_CI95':>18s} {'sign_top25':>10s}")
    for cell, ma, ca, dv, lo, hi, sg in report["summary_rows"]:
        print(f"{cell:9s} {ma:9.3f} {ca:9.3f} {dv:9.3f} "
              f"[{lo:7.3f},{hi:7.3f}] {sg:10.3f}")

    try:
        make_figure(report)
        print("figure: results/deepis_direct/figures/cell_specificity.{png,pdf}")
    except Exception as exc:  # figure is secondary; JSON is the deliverable
        print(f"WARNING: figure failed ({exc!r}); JSON still written to {out}")
    print(f"json: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
