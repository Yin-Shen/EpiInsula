#!/usr/bin/env python3
"""Fig7 case-study browser — an IMR-90 (fibroblast)-specific insulation boundary at the
COL3A1 promoter (chr2:188.97 Mb). IMR-90 (diploid fibroblast) vs K562 (erythroleukemia):
COL3A1 (type-III collagen, a defining fibroblast/ECM gene) is active in IMR-90 and silent
in K562, so IMR-90 forms a boundary at the COL3A1 promoter that K562 lacks. Same
pyGenomeTracks machinery/colours as fig5_panelB_browser.py. Boundary is obvious from the
insulation dip + Hi-C domain pinch (no annotation band needed)."""

import os
import sys
from pathlib import Path
import os, subprocess
import numpy as np, pandas as pd
import pyBigWig, cooler

ROOT = os.environ.get("EPIINSULA_ROOT", str(Path(__file__).resolve().parents[2]))
PGT_PYTHON = os.environ.get("PGT_PYTHON", sys.executable)
SEEDS = [42, 13, 99]; RES = 5000; BINOOF = 10_000
CHROM, W0, W1 = "chr2", 188_720_000, 189_220_000
MARK = 188_970_000; CID = 1; CHR_LEN = 242193529
SCR = f"{ROOT}/scratch_fig7"; os.makedirs(SCR, exist_ok=True)
RENDER = f"{ROOT}/scripts/deepis_direct/figures_v3_R/fig6_pgt_render.py"
MEAS, PRED = "#4A4A4A", "#1F4E79"
CTCF_C, ATAC_C, RAD_C, K4_C, K27_C = "#D1495B", "#2E86AB", "#33628E", "#5B8C5A", "#C99A2E"
MCOOL = {"imr90": os.environ.get("EPIINSULA_HIC_IMR90", f"{ROOT}/data/raw/hic_4dn/4DNFIJTOIGOI.mcool"),
         "k562": os.environ.get("EPIINSULA_HIC_K562", f"{ROOT}/data/raw/hic_4dn/4DNFI18UHVRO.mcool")}
BW = {
 "imr90": {"ATAC": f"{ROOT}/data/raw/IMR-90/IMR-90_ATAC-seq_ENCFF282RNO.bw",
           "CTCF": f"{ROOT}/data/raw/IMR-90/IMR-90_CTCF_ENCFF105FHL.bw",
           "RAD21": f"{ROOT}/data/raw/IMR-90/cohesin/ENCFF048PZI.bigWig",
           "H3K4me3": f"{ROOT}/data/raw/IMR-90/IMR-90_H3K4me3_ENCFF376ZIM.bw",
           "H3K27ac": f"{ROOT}/data/raw/IMR-90/IMR-90_H3K27ac_ENCFF699OAR.bw"},
 "k562": {"ATAC": f"{ROOT}/data/raw/K562/K562_ATAC-seq_ENCFF754EAC.bigWig",
          "CTCF": f"{ROOT}/data/raw/K562/K562_CTCF_ENCFF979PWH.bw",
          "RAD21": f"{ROOT}/data/raw/K562/cohesin/ENCFF320RTQ.bigWig",
          "H3K4me3": f"{ROOT}/data/raw/K562/K562_H3K4me3_ENCFF253TOF.bw",
          "H3K27ac": f"{ROOT}/data/raw/K562/K562_H3K27ac_ENCFF381NDD.bw"},
}
GENES = [("COL3A1", 188_974_373, 189_012_746, "+"), ("COL5A2", 189_031_898, 189_220_000, "+")]


def load_is(cell):
    preds = []; base = meas = None
    for sd in SEEDS:
        for f in range(5):
            fp = f"{ROOT}/results/deepis_direct/CLEAN_OOF_F{f}_{cell}_seed{sd}/test_predictions.npz"
            if not os.path.exists(fp): continue
            d = np.load(fp)
            m = (d["chrom"] == CID) & (d["pos"] >= W0) & (d["pos"] < W1)
            if m.sum() == 0: continue
            o = np.argsort(d["pos"][m]); pos = d["pos"][m][o].astype(int)
            preds.append(d["pred_std"][m][o].astype(float))
            if base is None: base, meas = pos, d["y_std"][m][o].astype(float)
            break
    pred = np.mean(np.vstack(preds), axis=0)
    ok = np.isfinite(meas) & np.isfinite(pred)
    return base[ok], meas[ok], pred[ok]


def wbw(path, pos, vals):
    bw = pyBigWig.open(path, "w"); bw.addHeader([(CHROM, CHR_LEN)]); s = pos.astype(int)
    bw.addEntries([CHROM]*len(s), s.tolist(), ends=(s+BINOOF).tolist(),
                  values=[float(v) for v in vals]); bw.close()


def region_cool(cell):
    clr = cooler.Cooler(f"{MCOOL[cell]}::/resolutions/{RES}")
    mat = clr.matrix(balance=True).fetch(f"{CHROM}:{W0}-{W1}")
    nloc = mat.shape[0]; off = W0 // RES; nb = int(np.ceil(CHR_LEN / RES))
    bins = pd.DataFrame({"chrom": CHROM, "start": np.arange(nb)*RES,
                         "end": np.minimum(np.arange(nb)*RES+RES, CHR_LEN)})
    rows = [(off+i, off+j, float(mat[i, j])) for i in range(nloc) for j in range(i, nloc)
            if np.isfinite(mat[i, j]) and mat[i, j] > 0]
    px = pd.DataFrame(rows, columns=["bin1_id", "bin2_id", "count"])
    out = f"{SCR}/{cell}_col3a1.cool"
    if os.path.exists(out): os.remove(out)
    cooler.create_cooler(out, bins=bins, pixels=px, dtypes={"count": np.float64},
                         symmetric_upper=True, ordered=True)
    return out, float(np.nanpercentile(mat[mat > 0], 94))


for cell in ("imr90", "k562"):
    pos, mz, pz = load_is(cell)
    wbw(f"{SCR}/{cell}_c3_meas.bw", pos, mz); wbw(f"{SCR}/{cell}_c3_pred.bw", pos, pz)
COOLS = {c: region_cool(c) for c in ("imr90", "k562")}
with open(f"{SCR}/c3_genes.bed", "w") as fh:
    for name, s, e, st in GENES:
        col = "180,60,40" if name == "COL3A1" else "44,94,58"
        ed = min(e, W1 - 3000)
        fh.write(f"{CHROM}\t{s}\t{ed}\t{name}\t0\t{st}\t{s}\t{ed}\t{col}\n")

ini = []; A = ini.append
def hic(cell, label):
    cool, mx = COOLS[cell]
    A("[hic]"); A(f"file = {cool}"); A(f"title = {label} Hi-C"); A("depth = 260000")
    A("transform = no"); A("file_type = hic_matrix"); A("show_masked_bins = false")
    A("colormap = Reds"); A("min_value = 0"); A(f"max_value = {mx:.4f}"); A("height = 3.0")
def isb(cell, label):
    A("[spacer]"); A("height = 0.05")
    A(f"[{cell}_meas]"); A(f"file = {SCR}/{cell}_c3_meas.bw"); A("file_type = bigwig")
    A(f"title = {label} insulation (z)"); A("type = fill"); A(f"color = {MEAS}")
    A("alpha = 0.45"); A("height = 1.4"); A("min_value = -3.2"); A("max_value = 2.6")
    A("overlay_previous = no")
    A(f"[{cell}_pred]"); A(f"file = {SCR}/{cell}_c3_pred.bw"); A("file_type = bigwig")
    A("type = line"); A(f"color = {PRED}"); A("line_width = 1.4")
    A("min_value = -3.2"); A("max_value = 2.6"); A("overlay_previous = share-y")
def sig(cell, tag, label, col, mx):
    A("[spacer]"); A("height = 0.02")
    A(f"[{cell}_{tag}]"); A(f"file = {BW[cell][tag]}"); A("file_type = bigwig")
    A(f"title = {label}"); A("type = fill"); A(f"color = {col}")
    A("min_value = 0"); A(f"max_value = {mx}"); A("height = 0.66")

for cell, lab in [("imr90", "IMR-90"), ("k562", "K562")]:
    hic(cell, lab); isb(cell, lab)
    sig(cell, "ATAC", "ATAC", ATAC_C, 20)
    sig(cell, "H3K4me3", "H3K4me3", K4_C, 48)   # COL3A1-promoter peak=43; shows unclipped
    sig(cell, "H3K27ac", "H3K27ac", K27_C, 22)
    sig(cell, "CTCF", "CTCF", CTCF_C, 8)
    sig(cell, "RAD21", "RAD21", RAD_C, 8)
    A("[spacer]"); A("height = 0.55")
A("[genes]"); A(f"file = {SCR}/c3_genes.bed"); A("file_type = bed"); A("title = ")
A("height = 0.9"); A("color = bed_rgb"); A("border_color = black"); A("labels = true")
A("fontsize = 11"); A("style = UCSC"); A("gene_rows = 1")
A("[x-axis]"); A("fontsize = 11"); A("where = bottom")
ini_path = f"{SCR}/col3a1.ini"; open(ini_path, "w").write("\n".join(ini))

png = f"{SCR}/fig7_col3a1.png"
rr = subprocess.run([PGT_PYTHON, RENDER, ini_path,
                     f"{CHROM}:{W0}-{W1}", png], capture_output=True, text=True)
if rr.returncode != 0:
    print("STDERR:\n", rr.stderr[-2500:]); raise SystemExit(rr.returncode)
print("rendered", png)
