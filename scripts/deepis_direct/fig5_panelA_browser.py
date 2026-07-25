#!/usr/bin/env python3
"""Fig5 panel A (Fig7-quality) — faithful within-cell reconstruction in GM12878
(chr10:61.6-62.9 Mb): the predicted insulation (navy) tracks the measured insulation
(gray fill) across a multi-domain region; every measured-IS boundary (dip) is
reproduced. Same pyGenomeTracks machinery / colours as fig7_col3a1_browser.py.
No dashed boundary lines (boundaries are read directly from the coincident dips)."""

import os
import sys
from pathlib import Path
import os, subprocess
import numpy as np, pandas as pd
import pyBigWig, cooler

ROOT = os.environ.get("EPIINSULA_ROOT", str(Path(__file__).resolve().parents[2]))
PGT_PYTHON = os.environ.get("PGT_PYTHON", sys.executable)
SEEDS = [42, 13, 99]; RES = 5000; BINOOF = 10_000
CHROM, W0, W1 = "chr10", 61_600_000, 62_900_000
CID = 9; CHR_LEN = 133797422
SCR = f"{ROOT}/scratch_fig5"; os.makedirs(SCR, exist_ok=True)
RENDER = f"{ROOT}/scripts/deepis_direct/figures_v3_R/fig6_pgt_render.py"
MEAS, PRED = "#4A4A4A", "#1F4E79"
CTCF_C, ATAC_C, RAD_C = "#D1495B", "#2E86AB", "#33628E"
MCOOL = f"{ROOT}/data/raw/hic_4dn/4DNFIXVAKX9Q_GM12878.mcool"
BW = {"ATAC": f"{ROOT}/data/raw/GM12878/GM12878_ATAC-seq_ENCFF603BJO.bw",
      "CTCF": f"{ROOT}/data/raw/GM12878/GM12878_CTCF_ENCFF734CUT.bw",
      "RAD21": f"{ROOT}/data/raw/GM12878/cohesin/ENCFF571ZJJ.bigWig"}


def load_track(tpl):
    preds = []; base = meas = None
    for sd in SEEDS:
        for f in range(5):
            fp = f"{ROOT}/results/deepis_direct/{tpl}_F{f}_gm12878_seed{sd}/test_predictions.npz"
            if not os.path.exists(fp): continue
            d = np.load(fp)
            m = (d["chrom"] == CID) & (d["pos"] >= W0) & (d["pos"] < W1)
            if m.sum() == 0: continue
            o = np.argsort(d["pos"][m]); pos = d["pos"][m][o].astype(int)
            preds.append(d["pred_std"][m][o].astype(float))
            if base is None: base, meas = pos, d["y_std"][m][o].astype(float)
            break
    return base, meas, np.mean(np.vstack(preds), axis=0)


def wbw(path, pos, vals):
    ok = np.isfinite(vals); bw = pyBigWig.open(path, "w"); bw.addHeader([(CHROM, CHR_LEN)])
    s = pos[ok].astype(int)
    bw.addEntries([CHROM]*len(s), s.tolist(), ends=(s+BINOOF).tolist(),
                  values=[float(v) for v in vals[ok]]); bw.close()


pos, mz, epi = load_track("CLEAN_OOF")
wbw(f"{SCR}/clean_meas.bw", pos, mz); wbw(f"{SCR}/clean_epi.bw", pos, epi)
clr = cooler.Cooler(f"{MCOOL}::/resolutions/{RES}")
mat = clr.matrix(balance=True).fetch(f"{CHROM}:{W0}-{W1}")
nloc = mat.shape[0]; off = W0 // RES; nb = int(np.ceil(CHR_LEN / RES))
bins = pd.DataFrame({"chrom": CHROM, "start": np.arange(nb)*RES,
                     "end": np.minimum(np.arange(nb)*RES+RES, CHR_LEN)})
rows = [(off+i, off+j, float(mat[i, j])) for i in range(nloc) for j in range(i, nloc)
        if np.isfinite(mat[i, j]) and mat[i, j] > 0]
cool = f"{SCR}/clean.cool"
if os.path.exists(cool): os.remove(cool)
cooler.create_cooler(cool, bins=bins, pixels=pd.DataFrame(rows, columns=["bin1_id", "bin2_id", "count"]),
                     dtypes={"count": np.float64}, symmetric_upper=True, ordered=True)
MX = float(np.nanpercentile(mat[mat > 0], 96))

ini = []; A = ini.append
A("[hic]"); A(f"file = {cool}"); A("title = GM12878 Hi-C"); A("depth = 650000")
A("transform = no"); A("file_type = hic_matrix"); A("show_masked_bins = false")
A("colormap = Reds"); A("min_value = 0"); A(f"max_value = {MX:.4f}"); A("height = 3.2")
A("[spacer]"); A("height = 0.05")
A("[meas]"); A(f"file = {SCR}/clean_meas.bw"); A("file_type = bigwig"); A("title = insulation (z)")
A("type = fill"); A(f"color = {MEAS}"); A("alpha = 0.4"); A("height = 1.6")
A("min_value = -3.4"); A("max_value = 3.8"); A("overlay_previous = no")
A("[epi]"); A(f"file = {SCR}/clean_epi.bw"); A("file_type = bigwig")
A("type = line"); A(f"color = {PRED}"); A("line_width = 1.5")
A("min_value = -3.4"); A("max_value = 3.8"); A("overlay_previous = share-y")
def sig(tag, label, col, mx):
    A("[spacer]"); A("height = 0.03")
    A(f"[{tag}]"); A(f"file = {BW[tag]}"); A("file_type = bigwig"); A(f"title = {label}")
    A("type = fill"); A(f"color = {col}"); A("min_value = 0"); A(f"max_value = {mx}"); A("height = 0.82")
sig("ATAC", "ATAC", ATAC_C, 12)
sig("CTCF", "CTCF", CTCF_C, 10)
sig("RAD21", "RAD21", RAD_C, 8)
A("[x-axis]"); A("fontsize = 11"); A("where = bottom")
ini_path = f"{SCR}/clean.ini"; open(ini_path, "w").write("\n".join(ini))

png = f"{SCR}/fig5_clean.png"
rr = subprocess.run([PGT_PYTHON, RENDER, ini_path,
                     f"{CHROM}:{W0}-{W1}", png], capture_output=True, text=True)
if rr.returncode != 0:
    print("STDERR:\n", rr.stderr[-2500:]); raise SystemExit(rr.returncode)
print("rendered", png)
