#!/usr/bin/env python3
"""Aggregate the Fig7 7E few-shot recovery campaign into the recovery curve.

For every target cell B and label budget k, pools the 5-fold OOF predictions
(3-seed prediction-average) into one raw pooled Pearson, for BOTH arms:
  * finetune : A->B warm start (A = best zero-shot source into B)
  * scratch  : train B from scratch at the same budget k
and places them against the two anchors read from the zero-shot transfer matrix:
  * zero-shot (budget 0)   = off-diagonal transfer from the same source A into B
  * within-cell (budget 1) = diagonal (B's own model)

Robust to partial completion: a (target, budget, arm) with fewer than
5 folds x 3 seeds present is reported with its coverage and skipped from the
headline. Writes results/deepis_direct/fig7_transfer/fewshot_recovery.json.
"""
from __future__ import annotations

import os

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
from scripts.deepis_direct.fig7_fewshot import best_zero_shot_source, budget_token  # noqa: E402

RES = ROOT / "results/deepis_direct"
TRANSFER = RES / "fig7_transfer/transfer_matrix_choiceB.json"
CELLS = ["h1hesc", "gm12878", "imr90", "k562"]
LBL = {"h1hesc": "H1-hESC", "gm12878": "GM12878", "imr90": "IMR-90", "k562": "K562"}
SEEDS = [42, 13, 99]
FOLDS = list(range(5))
BUDGETS = [0.005, 0.01, 0.05, 0.25]


def _pearson(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def pool_tagset(tag_of_fold):
    """3-seed-ensemble pooled Pearson over folds; tag_of_fold(fold)->tag. Returns
    (pearson, n_folds_present)."""
    per_fold = []
    for f in FOLDS:
        tag = tag_of_fold(f)
        seed_preds, chrom0, pos0, y0 = [], None, None, None
        ok = True
        for s in SEEDS:
            npz = RES / f"{tag}_seed{s}/test_predictions.npz"
            if not npz.exists():
                ok = False; break
            z = np.load(npz)
            c, p = z["chrom"].astype(np.int64), z["pos"].astype(np.int64)
            if chrom0 is None:
                chrom0, pos0, y0 = c, p, z["y_std"].astype(np.float64)
                seed_preds.append(z["pred_std"].astype(np.float64))
            else:
                key = {(int(cc), int(pp)): i for i, (cc, pp) in enumerate(zip(c, p))}
                sel = np.array([key[(int(cc), int(pp))] for cc, pp in zip(chrom0, pos0)], np.int64)
                seed_preds.append(z["pred_std"].astype(np.float64)[sel])
        if not ok:
            continue
        per_fold.append((np.mean(seed_preds, axis=0), y0))
    if not per_fold:
        return float("nan"), 0
    pred = np.concatenate([p for p, _ in per_fold])
    y = np.concatenate([yy for _, yy in per_fold])
    return _pearson(pred, y), len(per_fold)


def main() -> int:
    tm = json.loads(TRANSFER.read_text())["matrix_rows_source_cols_target"]
    best_src = best_zero_shot_source()
    out = {"design": "few-shot recovery; raw pooled OOF Pearson, 3-seed ensemble, clean 5-fold",
           "best_source_per_target": best_src, "budgets": BUDGETS, "targets": {}}
    print(f"{'target':9s} {'source':8s} {'zeroshot':>9s} " +
          " ".join(f"{f'ft@{k*100:g}%':>10s}" for k in BUDGETS) + f" {'within':>8s}")
    for tgt in CELLS:
        src = best_src[tgt]
        zshot = tm[src][tgt]["pearson_mean"]
        within = tm[tgt][tgt]["pearson_mean"]
        rec = {"source": src, "zero_shot": zshot, "within_cell": within, "finetune": {}, "scratch": {}}
        ft_cells, sc_cells = [], []
        for k in BUDGETS:
            tok = budget_token(k)
            ft, ftn = pool_tagset(lambda f: f"FS_ft_{src}2{tgt}_k{tok}_F{f}")
            sc, scn = pool_tagset(lambda f: f"FS_scratch_{tgt}_k{tok}_F{f}")
            recov = ((ft - zshot) / (within - zshot)) if np.isfinite(ft) and within > zshot else float("nan")
            rec["finetune"][f"{k}"] = {"pearson": ft, "n_folds": ftn,
                                       "recovery_frac": recov}
            rec["scratch"][f"{k}"] = {"pearson": sc, "n_folds": scn}
            ft_cells.append(f"{ft:.3f}({ftn})" if np.isfinite(ft) else f"--({ftn})")
        out["targets"][tgt] = rec
        print(f"{LBL[tgt]:9s} {src:8s} {zshot:9.3f} " +
              " ".join(f"{c:>10s}" for c in ft_cells) + f" {within:8.3f}")
    outp = RES / "fig7_transfer/fewshot_recovery.json"
    outp.write_text(json.dumps(out, indent=2))
    print(f"\nsaved {outp}")
    # recovery summary for complete budgets
    print("\nrecovery fraction (finetune reaches this share of the zero-shot->within-cell gap):")
    for tgt in CELLS:
        r = out["targets"][tgt]
        parts = [f"{k*100:g}%={r['finetune'][str(k)]['recovery_frac']:.0%}"
                 for k in BUDGETS if np.isfinite(r['finetune'][str(k)]['recovery_frac'])]
        print(f"  {LBL[tgt]:9s} " + "  ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
