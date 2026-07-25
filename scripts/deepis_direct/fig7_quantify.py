#!/usr/bin/env python3
"""Regenerate the quantitative payload of Fig7 panels D and E (deterministic, 3-seed).

Panel D  -> results/deepis_direct/fig7_col3a1_methodpreds.json
  Predicted insulation z at the COL3A1 boundary bin (chr2:188,970,000) per method, in the
  boundary cell IMR-90 (im_*) and in K562 (k_mean), over 3 seeds {42,13,99}.
Panel E  -> results/deepis_direct/fig7_recovery.json
  Genome-wide CELL-SPECIFIC boundary recovery fraction per method (IMR-90 vs K562), 3 seeds.
  Cell-specific boundaries are defined from MEASURED Hi-C ONLY (boundary-cell z < THR_HI,
  other-cell z > THR_LO) -> non-circular; a method "recovers" one when the boundary-cell
  prediction reaches z < CALL while the other cell correctly stays z > FLAT (cell-spec-correct).
Sources: each method's clean OOF predictions CMP_<tpl>_F*_<cell>_seed<s>/test_predictions.npz
Boundary calls use the thresholds defined in THRESHOLDS below.

Usage:  python fig7_quantify.py [--check]   (--check writes *_CHECK.json for verification)
"""

import os
from pathlib import Path
import glob, json, sys
import numpy as np

ROOT = os.environ.get("EPIINSULA_ROOT", str(Path(__file__).resolve().parents[2]))
SEEDS = [42, 13, 99]
CHROM_IDX, BND = 1, 188_970_000          # COL3A1 boundary, chr2 (0-indexed chrom id 1)
THR_HI, THR_LO = -1.5, -0.3              # boundary-cell strong / other-cell flat (measured)
CALL, FLAT = -1.0, -0.5                  # method calls a boundary / correctly flat
METH = {"EpiInsula": "CLEAN_OOF", "CT-TADB": "CMP_ct_tadb", "preciseTAD": "CMP_precisetad",
        "pTADS": "CMP_ptads", "MLP": "CMP_mlp", "SimpleCNN": "CMP_simplecnn"}
SUFFIX = "_CHECK" if "--check" in sys.argv else ""


def load_seed(cell, tpl, seed):
    """(chrom,pos) -> y, and (chrom,pos) -> pred, for one method/cell/seed across all folds."""
    ys, pr = {}, {}
    for f in glob.glob(f"{ROOT}/results/deepis_direct/{tpl}_*_{cell}_seed{seed}/test_predictions.npz"):
        d = np.load(f)
        for c, p, y, q in zip(d["chrom"], d["pos"], d["y_std"], d["pred_std"]):
            ys[(int(c), int(p))] = float(y); pr[(int(c), int(p))] = float(q)
    return ys, pr


DATA = {m: {cell: {s: load_seed(cell, tpl, s) for s in SEEDS} for cell in ("imr90", "k562")}
        for m, tpl in METH.items()}

# ---- Panel D: predicted z at COL3A1 per method, per seed ----
key = (CHROM_IDX, BND)
D = {}
for m in METH:
    im = [DATA[m]["imr90"][s][1][key] for s in SEEDS]
    k = [DATA[m]["k562"][s][1][key] for s in SEEDS]
    D[m] = {"im_mean": round(float(np.mean(im)), 3), "im_sd": round(float(np.std(im, ddof=1)), 3),
            "im_seeds": [round(v, 3) for v in im], "k_mean": round(float(np.mean(k)), 3)}

# ---- Panel E: genome-wide cell-specific boundary recovery ----
imr_y = DATA["EpiInsula"]["imr90"][SEEDS[0]][0]     # measured y is seed-invariant (ground truth)
k_y = DATA["EpiInsula"]["k562"][SEEDS[0]][0]
common = sorted(set(imr_y) & set(k_y))
imr_spec = [x for x in common if imr_y[x] < THR_HI and k_y[x] > THR_LO]
k_spec = [x for x in common if k_y[x] < THR_HI and imr_y[x] > THR_LO]
n_spec = len(imr_spec) + len(k_spec)

E = {}
for m in METH:
    perseed = []
    for s in SEEDS:
        ip = DATA[m]["imr90"][s][1]; kp = DATA[m]["k562"][s][1]
        hits = ([(ip[x] < CALL and kp.get(x, 0) > FLAT) for x in imr_spec if x in ip]
                + [(kp[x] < CALL and ip.get(x, 0) > FLAT) for x in k_spec if x in kp])
        perseed.append(round(float(np.mean(hits)), 3))
    E[m] = {"mean": round(float(np.mean(perseed)), 3), "perseed": perseed}

json.dump(D, open(f"{ROOT}/results/deepis_direct/fig7_col3a1_methodpreds{SUFFIX}.json", "w"), indent=2)
json.dump({"n": n_spec, "methods": E},
          open(f"{ROOT}/results/deepis_direct/fig7_recovery{SUFFIX}.json", "w"), indent=2)
print("panel D im_mean:", {m: D[m]["im_mean"] for m in METH})
print("panel D im_seeds EpiInsula:", D["EpiInsula"]["im_seeds"])
print("panel E n =", n_spec, "(imr_spec", len(imr_spec), "k_spec", len(k_spec), ")")
print("panel E mean:", {m: E[m]["mean"] for m in METH})
