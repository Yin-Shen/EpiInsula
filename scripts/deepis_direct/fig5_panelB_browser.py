#!/usr/bin/env python3
"""Fig5 panel B (honest) — EpiInsula localizes the strong insulation boundary at the BCL6
locus (GM12878, chr3:187.72-187.74 Mb) within ~1-2 bins (10-20 kb), confirmed at higher
resolution by same-cell-type Micro-C. BCL6 = germinal-centre B-cell master TF / lymphoma
oncogene, a B-lineage landmark (apt for lymphoblastoid GM12878); here it is a structural,
CTCF-anchored boundary, no claim about its transcription in GM12878.
Tracks: standard Hi-C 10 kb (soft) + Micro-C 2 kb (sharp), insulation (measured fill z=-5.7 min
+ EpiInsula line z=-3.9 min: both DIP at the boundary but predicted AMPLITUDE is compressed),
CTCF + RAD21 co-localized occupancy, genes. NOTES: CTCF/RAD21 are MODEL INPUTS, so their
co-localization describes what the model reads, not independent validation; Micro-C (same cell
type) confirms the boundary is not a low-resolution/protocol artifact, not orthogonal biology.
No 'beats the experiment' claim."""

import os
import sys
from pathlib import Path
import os, subprocess
import numpy as np, pandas as pd, pyBigWig, cooler

ROOT = os.environ.get("EPIINSULA_ROOT", str(Path(__file__).resolve().parents[2]))
PGT_PYTHON = os.environ.get("PGT_PYTHON", sys.executable)
SEEDS = [42, 13, 99]; BINOOF = 10_000
CHROM, W0, W1 = "chr3", 187_600_000, 187_880_000
MARK = 187_730_000; CID = 2; CHR_LEN = 198295559   # band centred on the insulation trough (pred-min 187.72, meas-min 187.73)
SCR = f"{ROOT}/scratch_fig5"; RENDER = f"{ROOT}/scripts/deepis_direct/figures_v3_R/fig6_pgt_render.py"
MEAS, PRED = "#4A4A4A", "#1F4E79"; CTCF_C, ATAC_C, RAD_C = "#D1495B", "#2E86AB", "#33628E"
STD = f"{ROOT}/data/raw/hic_4dn/4DNFIXVAKX9Q_GM12878.mcool"
MICROC = os.environ.get("EPIINSULA_MICROC_GM12878", f"{ROOT}/data/raw/microc/GM12878_microc.mcool")
BW = {"ATAC": f"{ROOT}/data/raw/GM12878/GM12878_ATAC-seq_ENCFF603BJO.bw",
      "CTCF": f"{ROOT}/data/raw/GM12878/GM12878_CTCF_ENCFF734CUT.bw",
      "RAD21": f"{ROOT}/data/raw/GM12878/cohesin/ENCFF571ZJJ.bigWig"}
GENES = [("RTP2", 187_698_259, 187_702_557, "-"), ("BCL6", 187_721_377, 187_745_725, "-")]


def load():
    preds = []; base = meas = None
    for sd in SEEDS:
        for f in range(5):
            fp = f"{ROOT}/results/deepis_direct/CLEAN_OOF_F{f}_gm12878_seed{sd}/test_predictions.npz"
            if not os.path.exists(fp): continue
            d = np.load(fp); m = (d["chrom"] == CID) & (d["pos"] >= W0) & (d["pos"] < W1)
            if m.sum() == 0: continue
            o = np.argsort(d["pos"][m]); pos = d["pos"][m][o].astype(int)
            preds.append(d["pred_std"][m][o].astype(float))
            if base is None: base, meas = pos, d["y_std"][m][o].astype(float)
            break
    return base, meas, np.mean(np.vstack(preds), axis=0)


def wbw(path, pos, vals):
    ok = np.isfinite(vals); bw = pyBigWig.open(path, "w"); bw.addHeader([(CHROM, CHR_LEN)]); s = pos[ok].astype(int)
    bw.addEntries([CHROM]*len(s), s.tolist(), ends=(s+BINOOF).tolist(), values=[float(v) for v in vals[ok]]); bw.close()


def region_cool(path, res, tag, pct):
    clr = cooler.Cooler(f"{path}::/resolutions/{res}")
    mat = clr.matrix(balance=True).fetch(f"{CHROM}:{W0}-{W1}")
    nloc = mat.shape[0]; off = W0 // res; nb = int(np.ceil(CHR_LEN / res))
    bins = pd.DataFrame({"chrom": CHROM, "start": np.arange(nb)*res, "end": np.minimum(np.arange(nb)*res+res, CHR_LEN)})
    rows = [(off+i, off+j, float(mat[i, j])) for i in range(nloc) for j in range(i, nloc)
            if np.isfinite(mat[i, j]) and mat[i, j] > 0]
    out = f"{SCR}/bcl6_{tag}.cool"
    if os.path.exists(out): os.remove(out)
    cooler.create_cooler(out, bins=bins, pixels=pd.DataFrame(rows, columns=["bin1_id", "bin2_id", "count"]),
                         dtypes={"count": np.float64}, symmetric_upper=True, ordered=True)
    return out, float(np.nanpercentile(mat[mat > 0], pct))


pos, mz, epi = load()
wbw(f"{SCR}/bcl6_meas.bw", pos, mz); wbw(f"{SCR}/bcl6_epi.bw", pos, epi)
# standard Hi-C: coarse 10 kb, soft contrast (looks blurrier);
# Micro-C: fine 2 kb, high contrast (crisp, saturated domains + sharp boundary notch)
std_cool, std_mx = region_cool(STD, 10000, "std", 96)
mc_cool, mc_mx = region_cool(MICROC, 2000, "mc", 80)
with open(f"{SCR}/bcl6_genes.bed", "w") as fh:
    for nm, s, e, st in GENES:
        col = "180,60,40" if nm == "BCL6" else "44,94,58"
        fh.write(f"{CHROM}\t{max(s,W0+2000)}\t{min(e,W1-2000)}\t{nm}\t0\t{st}\t{s}\t{e}\t{col}\n")
open(f"{SCR}/bcl6_band.bed", "w").write(f"{CHROM}\t{MARK-11000}\t{MARK+11000}\tb\n")

ini = []; A = ini.append
def hic(cool, mx, label):
    A("[hic]"); A(f"file = {cool}"); A(f"title = {label}"); A("depth = 150000"); A("transform = no")
    A("file_type = hic_matrix"); A("show_masked_bins = false"); A("colormap = Reds")
    A("min_value = 0"); A(f"max_value = {mx:.4f}"); A("height = 2.7")
hic(std_cool, std_mx, "GM12878 standard Hi-C")
A("[spacer]"); A("height = 0.18")
hic(mc_cool, mc_mx, "GM12878 Micro-C")
A("[spacer]"); A("height = 0.28")
A("[meas]"); A(f"file = {SCR}/bcl6_meas.bw"); A("file_type = bigwig"); A("title = insulation (z)")
A("type = fill"); A(f"color = {MEAS}"); A("alpha = 0.42"); A("height = 1.8")
A("min_value = -6.2"); A("max_value = 2.6"); A("overlay_previous = no")
A("[epi]"); A(f"file = {SCR}/bcl6_epi.bw"); A("file_type = bigwig"); A("type = line")
A(f"color = {PRED}"); A("line_width = 1.6"); A("min_value = -6.2"); A("max_value = 2.6"); A("overlay_previous = share-y")
def sig(tag, label, col, mx):
    A("[spacer]"); A("height = 0.03"); A(f"[{tag}]"); A(f"file = {BW[tag]}"); A("file_type = bigwig")
    A(f"title = {label}"); A("type = fill"); A(f"color = {col}"); A("min_value = 0"); A(f"max_value = {mx}"); A("height = 0.8")
sig("ATAC", "ATAC", ATAC_C, 12); sig("CTCF", "CTCF", CTCF_C, 10); sig("RAD21", "RAD21", RAD_C, 8)
A("[spacer]"); A("height = 0.10")
A("[genes]"); A(f"file = {SCR}/bcl6_genes.bed"); A("file_type = bed"); A("title = ")
A("height = 1.1"); A("color = bed_rgb"); A("border_color = black"); A("labels = true"); A("fontsize = 11"); A("style = UCSC"); A("gene_rows = 2")
A("[x-axis]"); A("fontsize = 11"); A("where = bottom")
open(f"{SCR}/bcl6.ini", "w").write("\n".join(ini))
png = f"{SCR}/fig5_bcl6.png"        # BCL6 locus (chr3); loaded by fig5_biology.R
rr = subprocess.run([PGT_PYTHON, RENDER, f"{SCR}/bcl6.ini", f"{CHROM}:{W0}-{W1}", png], capture_output=True, text=True)
print("STDERR:\n"+rr.stderr[-1800:] if rr.returncode else "rendered "+png)
