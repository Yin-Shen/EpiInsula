#!/usr/bin/env python3
"""Fig5 panel B (honest version) — find a clean STRONG boundary in GM12878 that
EpiInsula accurately localizes and Micro-C confirms at higher resolution:
  measured 1-D IS strongly negative (real boundary) AND EpiInsula predicts it (both dip),
  strong convergent CTCF+RAD21 anchor, sharp mappable Micro-C boundary, recognizable gene.
This is 'the model precisely localizes real boundaries, confirmed by Micro-C' -- no
'beats the experiment' claim."""

import os
from pathlib import Path
import glob, csv
import numpy as np, pyBigWig, cooler

ROOT = os.environ.get("EPIINSULA_ROOT", str(Path(__file__).resolve().parents[2])); BIN = 10_000
ANNO = os.environ.get("EPIINSULA_GENE_BED", f"{ROOT}/data/annotation/genes_pc.bed")
CTCFbw = f"{ROOT}/data/raw/GM12878/GM12878_CTCF_ENCFF734CUT.bw"
RADbw = f"{ROOT}/data/raw/GM12878/cohesin/ENCFF571ZJJ.bigWig"
MICROC = os.environ.get("EPIINSULA_MICROC_GM12878", f"{ROOT}/data/raw/microc/GM12878_microc.mcool")
# B-cell / immune / recognizable gene bonus
MARKERS = {"CD19","MS4A1","PAX5","EBF1","CD79A","CD79B","IRF8","BANK1","CIITA","CD40",
           "POU2AF1","BCL2","RUNX3","CD22","BLK","CD86","BCL6","IRF4","CD180","FCRL6",
           "CD40LG","CD74","SPIB","POU2F2","TCF3","IKZF1","IKZF3","STAT3","MYC","BCL11A",
           "ETS1","LYN","SYK","BTK","CD37","CD24","CR2","FCER2","LTB","TNFRSF13B"}


def load():
    ys, pr = {}, {}
    for f in glob.glob(f"{ROOT}/results/deepis_direct/CLEAN_OOF_*_gm12878_seed*/test_predictions.npz"):
        d = np.load(f)
        for c, p, y, q in zip(d["chrom"], d["pos"], d["y_std"], d["pred_std"]):
            k = (int(c), int(p)); ys[k] = float(y); pr.setdefault(k, []).append(float(q))
    return ys, {k: float(np.mean(v)) for k, v in pr.items()}


genes = []
for r in csv.reader(open(ANNO), delimiter="\t"):
    genes.append((r[0], int(r[1]), int(r[2]), r[3], r[5] if len(r) > 5 else "+"))
by_chr = {}
for g in genes: by_chr.setdefault(g[0], []).append(g)
def near(chrom, c, win=60000):
    out = []
    for gc, s, e, nm, st in by_chr.get(chrom, []):
        if gc == chrom and s < c + win and e > c - win:
            tss = s if st == "+" else e
            out.append((nm, int((tss - c) / 1000)))
    return sorted(out, key=lambda x: abs(x[1]))

clr2 = cooler.Cooler(f"{MICROC}::/resolutions/2000")
def microc(chrom, p, half=120000):
    b = clr2.bins().fetch(f"{chrom}:{p-half}-{p+half}")
    if b["weight"].isna().mean() > 0.1: return None
    M = np.nan_to_num(np.asarray(clr2.matrix(balance=True).fetch(f"{chrom}:{p-half}-{p+half}")))
    n = M.shape[0]; m = n // 2
    if M[np.triu_indices(n, 1)].sum() < 1e-9: return None
    L = M[:m, :m][np.triu_indices(m, 1)].mean(); R = M[m:, m:][np.triu_indices(n - m, 1)].mean()
    return float(M[:m, m:].mean() / (((L + R) / 2) + 1e-12))

ys, ei = load()
ct = pyBigWig.open(CTCFbw); rad = pyBigWig.open(RADbw)
# strong real boundary, accurately predicted, strong CTCF+RAD21
cand = [k for k in ys if ys[k] < -2.5 and ei.get(k, 0) < -1.8]
print(f"strong boundaries (measured<-2.5, EpiInsula<-1.8): {len(cand)}")
rows = []
for ch, p in cand:
    chrom = f"chr{ch+1}"; c = p + BIN // 2
    ctm = ct.stats(chrom, c-5000, c+5000, type="max")[0] or 0
    radm = rad.stats(chrom, c-5000, c+5000, type="max")[0] or 0
    if ctm < 60 or radm < 40: continue
    mc = microc(chrom, p)
    if mc is None or mc > 0.14: continue         # sharp mappable Micro-C boundary
    nb = near(chrom, c)
    marker = next((f"{nm}({d})" for nm, d in nb if nm in MARKERS and abs(d) <= 40), None)
    rows.append(dict(chrom=chrom, pos=p, meas=round(ys[(ch, p)], 2), Epi=round(ei[(ch, p)], 2),
                     microc=round(mc, 3), CTCF=round(ctm, 0), RAD21=round(radm, 0),
                     marker=marker or "-", near=",".join(f"{nm}({d})" for nm, d in nb[:4])))
# marker genes first, then sharpest Micro-C + strongest boundary
rows.sort(key=lambda r: (r["marker"] == "-", r["microc"], r["meas"]))
hdr = ["chrom", "pos", "meas", "Epi", "microc", "CTCF", "RAD21", "marker", "near"]
print("  ".join(hdr))
for r in rows[:25]:
    print("  ".join(str(r[h]) for h in hdr))
with open(f"{ROOT}/results/deepis_direct/fig5_strong_candidates.tsv", "w") as fh:
    w = csv.DictWriter(fh, fieldnames=hdr, delimiter="\t"); w.writeheader()
    for r in rows: w.writerow(r)
print(f"\nwrote {len(rows)} strong Micro-C-confirmed boundaries")
