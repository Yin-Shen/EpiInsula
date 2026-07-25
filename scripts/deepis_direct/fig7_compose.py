#!/usr/bin/env python3
"""Compose Figure 7 (hero biological figure) — IMR-90-specific boundary at COL3A1.
 A  IMR-90 vs K562 browser (Hi-C + insulation + activity/architectural tracks)
 B  chromatin at the boundary: IMR-90-specific active COL3A1 promoter + cohesin
 C  CN-control: the boundary cell (IMR-90) is copy-number-neutral (~1.0x chrom median,
    flat); K562 has a regional copy-number depletion (~0.5x) but no boundary -> the
    boundary is called in the diploid cell and is not a coverage artifact
 D  method comparison at the COL3A1 boundary (3-seed): EpiInsula crosses the boundary
    threshold while the shown published TAD callers and simple DL baselines do not
    (task-matched comparison, NOT a strict-uniqueness claim)
 E  genome-wide cell-specific boundary recovery per method (3-seed +/- SD)
Comparison set: EpiInsula vs CT-TADB / preciseTAD / pTADS / MLP / SimpleCNN (published TAD
callers + simple DL baselines; the linear/tree regressors Ridge/XGBoost from Fig3 are not
boundary callers and are omitted here). IMR-90 diploid fibroblast vs K562 -> the boundary
cell is copy-number-neutral (no CNV confound). ChIP/ATAC in panels A-B are MODEL INPUTS
(descriptive co-localization, not independent validation).
"""

import os
from pathlib import Path
import glob, json
import numpy as np
try:  # only needed when recomputing panels B/C from the raw bigWig / mcool files
    import pyBigWig, cooler
except ImportError:
    pyBigWig = cooler = None
import matplotlib; matplotlib.use("Agg")
_MPL_PUBLISHED = "3.8.4"
if matplotlib.__version__ != _MPL_PUBLISHED and os.environ.get("EPIINSULA_ALLOW_MPL_MISMATCH") != "1":
    raise SystemExit(
        f"Figure 7 was published with matplotlib {_MPL_PUBLISHED}; this interpreter has "
        f"{matplotlib.__version__}. Text metrics differ between versions, which shifts the "
        f"panel layout by a few pixels (the plotted values are unaffected).\n"
        f"Install the pinned environment (requirements-figures.txt) or set "
        f"EPIINSULA_ALLOW_MPL_MISMATCH=1 to render anyway.")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm, gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.image as mpimg

for p in ["/usr/share/fonts/msttcore/arial.ttf", "/usr/share/fonts/msttcore/arialbd.ttf"]:
    try: fm.fontManager.addfont(p)
    except Exception: pass
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

ROOT = os.environ.get("EPIINSULA_ROOT", str(Path(__file__).resolve().parents[2]))
CHROM, CID, BND = "chr2", 1, 188_970_000
W0, W1 = 188_720_000, 189_220_000
NAVY, GRAY = "#1F4E79", "#B9C4D0"
IMR_C, K_C = "#4C9F70", "#D1495B"   # canonical CELL_COLS (IMR-90 green, K562 rose)
MEAS, PRED = "#4A4A4A", "#1F4E79"
MCOOL = {"imr90": os.environ.get("EPIINSULA_HIC_IMR90", f"{ROOT}/data/raw/hic_4dn/4DNFIJTOIGOI.mcool"),
         "k562": os.environ.get("EPIINSULA_HIC_K562", f"{ROOT}/data/raw/hic_4dn/4DNFI18UHVRO.mcool")}
BW = {"imr90": {"H3K4me3": f"{ROOT}/data/raw/IMR-90/IMR-90_H3K4me3_ENCFF376ZIM.bw",
                "H3K27ac": f"{ROOT}/data/raw/IMR-90/IMR-90_H3K27ac_ENCFF699OAR.bw",
                "ATAC": f"{ROOT}/data/raw/IMR-90/IMR-90_ATAC-seq_ENCFF282RNO.bw",
                "CTCF": f"{ROOT}/data/raw/IMR-90/IMR-90_CTCF_ENCFF105FHL.bw",
                "RAD21": f"{ROOT}/data/raw/IMR-90/cohesin/ENCFF048PZI.bigWig"},
      "k562": {"H3K4me3": f"{ROOT}/data/raw/K562/K562_H3K4me3_ENCFF253TOF.bw",
               "H3K27ac": f"{ROOT}/data/raw/K562/K562_H3K27ac_ENCFF381NDD.bw",
               "ATAC": f"{ROOT}/data/raw/K562/K562_ATAC-seq_ENCFF754EAC.bigWig",
               "CTCF": f"{ROOT}/data/raw/K562/K562_CTCF_ENCFF979PWH.bw",
               "RAD21": f"{ROOT}/data/raw/K562/cohesin/ENCFF320RTQ.bigWig"}}
METH = ["EpiInsula", "CT-TADB", "preciseTAD", "pTADS", "MLP", "SimpleCNN"]
barcol = lambda m: NAVY if m == "EpiInsula" else GRAY


_CACHE_PATH = f"{ROOT}/figure_data/fig7_panelBC_cache.json"
# The raw files win when they are present, so panels B/C can always be verified
# against them; the cache is the fallback that makes the figure rebuildable
# without the ~24 GB of bigWig/.mcool input.  EPIINSULA_FIG7_FORCE_CACHE=1 pins
# the cache even when the raw files exist.
_RAW_PRESENT = (pyBigWig is not None and cooler is not None
                and all(os.path.exists(p) for c in BW for p in BW[c].values())
                and all(os.path.exists(p) for p in MCOOL.values()))
_USE_CACHE = os.path.exists(_CACHE_PATH) and (
    not _RAW_PRESENT or os.environ.get("EPIINSULA_FIG7_FORCE_CACHE") == "1")
_CACHE = json.load(open(_CACHE_PATH)) if _USE_CACHE else None
if _CACHE is None and not _RAW_PRESENT:
    raise SystemExit(
        "Figure 7 panels B/C need either figure_data/fig7_panelBC_cache.json or the raw "
        "bigWig/.mcool inputs; neither was found.")


def bwmean(cell, mark, half=5000):
    if _CACHE is not None:
        return float(_CACHE["bwmean"][cell][mark])
    h = pyBigWig.open(BW[cell][mark]); v = h.stats(CHROM, BND - half, BND + half, type="mean")[0]
    h.close(); return float(v) if v else 0.0


def coverage_profile(cell):
    # honest normalization: full-row cis coverage per bin, divided by the TRUE
    # chromosome-wide median (not the local-window median). This shows K562's
    # regional copy-number depletion (~0.5x) instead of masking it.
    if _CACHE is not None:
        c = _CACHE["coverage"][cell]
        return np.asarray(c["pos"]), np.asarray(c["val"])
    clr = cooler.Cooler(f"{MCOOL[cell]}::/resolutions/10000")
    full = np.asarray(clr.matrix(balance=False, sparse=True).fetch(CHROM).sum(axis=1)).ravel().astype(float)
    med = np.median(full[full > 0])
    b0, b1 = W0 // 10000, W1 // 10000
    pos = np.arange(b0, b1) * 10000
    return pos, full[b0:b1] / med


col3a1 = json.load(open(f"{ROOT}/results/deepis_direct/fig7_col3a1_methodpreds.json"))
recj = json.load(open(f"{ROOT}/results/deepis_direct/fig7_recovery.json"))
rec, recn = recj["methods"], recj["n"]

fig = plt.figure(figsize=(7.2, 9.7))
outer = gridspec.GridSpec(2, 1, height_ratios=[4.7, 3.05], hspace=0.05,
                          left=0.088, right=0.975, top=0.985, bottom=0.055)
axA = fig.add_subplot(outer[0]); axA.axis("off")
axA.imshow(mpimg.imread(f"{ROOT}/scratch_fig7/fig7_col3a1.png"))
axA.text(-0.01, 1.005, "A", transform=axA.transAxes, fontsize=13, fontweight="bold", va="top")
axA.legend(handles=[Patch(facecolor=MEAS, alpha=0.45, label="measured insulation"),
                    Line2D([0], [0], color=PRED, lw=1.5, label="EpiInsula predicted")],
           loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=6.6,
           frameon=False, handlelength=1.4, columnspacing=1.8)

grid = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1], hspace=0.66, wspace=0.32)

# ---- B: aligned mechanism ----
axB = fig.add_subplot(grid[0, 0])
marks = ["H3K4me3", "H3K27ac", "ATAC", "CTCF", "RAD21"]
im = [bwmean("imr90", m) for m in marks]; k = [bwmean("k562", m) for m in marks]
x = np.arange(len(marks)); w = 0.38
axB.bar(x - w/2, im, w, color=IMR_C, label="IMR-90")
axB.bar(x + w/2, k, w, color=K_C, label="K562")
axB.set_xticks(x); axB.set_xticklabels(marks, fontsize=6.0, rotation=22, ha="right")
axB.set_ylabel("ChIP / ATAC signal\nat boundary", fontsize=7)
axB.legend(fontsize=6, frameon=False, loc="upper right", handlelength=1.1)
axB.set_ylim(0, max(im) * 1.25)
for i in range(len(marks)):
    axB.text(x[i] - w/2, im[i] + max(im)*0.02, f"{im[i]/(k[i]+1e-6):.1f}×",
             fontsize=5.8, color=IMR_C, fontweight="bold", ha="center", va="bottom")
axB.text(-0.26, 1.07, "B", transform=axB.transAxes, fontsize=13, fontweight="bold", va="top")

# ---- C: CN-control ----
axC = fig.add_subplot(grid[0, 1])
for cell, col, lab in [("imr90", IMR_C, "IMR-90"), ("k562", K_C, "K562")]:
    pos, cov = coverage_profile(cell)
    axC.plot(pos / 1e6, cov, color=col, lw=1.0, label=lab)
axC.axvline(BND / 1e6, color="#999", lw=0.7, ls=(0, (2, 2)))
axC.axhline(1.0, color="#999", lw=0.5, ls=(0, (3, 2)))
axC.set_ylim(0, 2.0); axC.set_xlabel("chr2 (Mb)", fontsize=7)
axC.set_ylabel("raw cis coverage\n(/ chrom median)", fontsize=7)
axC.legend(fontsize=6, frameon=False, loc="upper right", handlelength=1.1)
axC.text(-0.26, 1.07, "C", transform=axC.transAxes, fontsize=13, fontweight="bold", va="top")

# ---- D: method comparison at COL3A1 (3-seed) ----
axD = fig.add_subplot(grid[1, 0])
dv = [col3a1[m]["im_mean"] for m in METH]; de = [col3a1[m]["im_sd"] for m in METH]
axD.bar(range(len(METH)), dv, yerr=de, color=[barcol(m) for m in METH], width=0.66,
        error_kw=dict(lw=0.7, capsize=1.8))
axD.axhline(-1.0, color="#555", lw=0.7, ls=(0, (3, 2)))
axD.text(3.0, -1.5, "boundary threshold", fontsize=6.5, color="#333", va="center", ha="center")
axD.axhline(0, color="#999", lw=0.5); axD.invert_yaxis()
axD.annotate("stronger\nboundary", xy=(5.3, -1.9), fontsize=6.2, color="#555", ha="center", va="center")
axD.set_xticks(range(len(METH))); axD.set_xticklabels(METH, fontsize=5.9, rotation=25, ha="right")
axD.set_ylabel("predicted insulation z\nat COL3A1 (IMR-90)", fontsize=7)
axD.text(-0.26, 1.07, "D", transform=axD.transAxes, fontsize=13, fontweight="bold", va="top")

# ---- E: genome-wide recovery (3-seed +/- SD) ----
axE = fig.add_subplot(grid[1, 1])
order = METH  # same fixed order as panel D for cross-panel comparison
ev = [rec[m]["mean"] for m in order]
ee = [float(np.std(rec[m]["perseed"], ddof=1)) for m in order]
axE.bar(range(len(order)), ev, yerr=ee, color=[barcol(m) for m in order], width=0.66,
        error_kw=dict(lw=0.7, capsize=1.8))
axE.set_xticks(range(len(order))); axE.set_xticklabels(order, fontsize=5.9, rotation=25, ha="right")
axE.set_ylabel("cell-specific boundaries\nrecovered (fraction)", fontsize=7)
axE.set_ylim(0, max(ev) * 1.2)
axE.text(0.98, 0.96, f"n={recn}", transform=axE.transAxes, ha="right", va="top", fontsize=5.6, color="#777")
axE.text(-0.26, 1.07, "E", transform=axE.transAxes, fontsize=13, fontweight="bold", va="top")

fig.savefig(f"{ROOT}/figures/main_v3_R/Fig7.pdf", dpi=600, bbox_inches="tight")
fig.savefig(f"{ROOT}/figures/main_v3_R/Fig7.png", dpi=600, bbox_inches="tight")
print("saved Fig7")
print(" B IMR90:", [round(v, 1) for v in im], "K562:", [round(v, 1) for v in k])
print(" D:", [(m, col3a1[m]["im_mean"]) for m in METH])
print(" E:", [(m, rec[m]["mean"]) for m in order])
