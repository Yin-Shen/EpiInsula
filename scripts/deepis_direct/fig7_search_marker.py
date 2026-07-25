#!/usr/bin/env python3
"""Re-search for the Fig7 case study WITHOUT EpiTADformer (dropped as a comparison method).
Criterion = only EpiInsula CORRECTLY predicts the cell-specific boundary: EpiInsula predicts
a boundary in cell A AND keeps cell B flat, and NO remaining competitor
(CT-TADB, preciseTAD, pTADS, MLP, SimpleCNN) does both. Ranked to surface loci next to
cell-type MARKER genes (strong biology) with a clean measured binary contrast.
"""

import os
from pathlib import Path
import glob, csv
import numpy as np

ROOT = os.environ.get("EPIINSULA_ROOT", str(Path(__file__).resolve().parents[2])); BIN = 10_000
CELLS = ["gm12878", "imr90", "k562"]
# EpiTADformer intentionally excluded
METH = {"EpiInsula": "CLEAN_OOF", "CT-TADB": "CMP_ct_tadb", "preciseTAD": "CMP_precisetad",
        "pTADS": "CMP_ptads", "MLP": "CMP_mlp", "SimpleCNN": "CMP_simplecnn"}
COMPET = [m for m in METH if m != "EpiInsula"]
ANNO = os.environ.get("EPIINSULA_GENE_BED", f"{ROOT}/data/annotation/genes_pc.bed")

# cell-type marker genes (autosomal) — for biology-first ranking
MARKERS = {
 "gm12878": {"CD19","MS4A1","PAX5","EBF1","CD79A","CD79B","IRF8","BANK1","CIITA","CD40","POU2AF1",
             "BCL2","RUNX3","SPIB","POU2F2","TCF3","CR2","CD22","BLK","TNFRSF13B","CD86","BCL6",
             "IRF4","FCRLA","VPREB3","CD24","IGLL5","FCER2","TCL1A","BCL2A1","LTB"},
 "imr90": {"COL1A1","COL1A2","COL3A1","COL5A1","COL6A1","COL6A2","COL6A3","FN1","ACTA2","PDGFRA",
           "PDGFRB","THY1","LOX","LUM","DCN","POSTN","TAGLN","FBN1","ELN","MMP2","TWIST2","PRRX1",
           "COL5A2","SERPINE1","TIMP1","VIM","ZEB1","SNAI2","LOXL1","CDH2","NECTIN3"},
 "k562": {"KLF1","HBB","HBA1","HBA2","GYPA","TAL1","SLC4A1","EPB42","ANK1","CD36","NFE2","GYPB",
          "SLC25A37","TFRC","EPOR","HBD","HBG1","HBG2","AHSP","GATA2","MYB","LMO2","GYPC","RHAG",
          "SPTA1","KEL","ALAD","BLVRB"},
}


def load(cell, tpl):
    ys, pr = {}, {}
    for f in glob.glob(f"{ROOT}/results/deepis_direct/{tpl}_*_{cell}_seed*/test_predictions.npz"):
        d = np.load(f)
        for c, p, y, q in zip(d["chrom"], d["pos"], d["y_std"], d["pred_std"]):
            k = (int(c), int(p)); ys[k] = float(y); pr.setdefault(k, []).append(float(q))
    return ys, {k: float(np.mean(v)) for k, v in pr.items()}


print("loading (3 cells x 6 methods, EpiTADformer excluded) ...")
Y = {}; P = {}
for cell in CELLS:
    for m, tpl in METH.items():
        ys, pr = load(cell, tpl)
        if m == "EpiInsula": Y[cell] = ys
        P[(cell, m)] = pr

genes = []
for r in csv.reader(open(ANNO), delimiter="\t"):
    genes.append((r[0], int(r[1]), int(r[2]), r[3], r[5] if len(r) > 5 else "+"))
by_chr = {}
for g in genes: by_chr.setdefault(g[0], []).append(g)


def inside_body(chrom, c):
    for gc, s, e, name, st in by_chr.get(chrom, []):
        if gc == chrom and s + 3000 < c < e - 3000:
            return name  # deep inside a gene body (>3kb from either end)
    return None


def neighbors(chrom, c, win=100000):
    out = []
    for gc, s, e, name, st in by_chr.get(chrom, []):
        if gc == chrom and s < c + win and e > c - win:
            tss = s if st == "+" else e
            out.append((name, int((tss - c) / 1000)))
    return sorted(out, key=lambda x: abs(x[1]))


def wmin(ys, ch, p, half=30000):
    v = [ys.get((ch, q)) for q in range(p - half, p + half + 1, BIN)]
    v = [x for x in v if x is not None]
    return min(v) if v else 1.0


CALL, FLAT = -1.0, -0.4
rows = []
for A in CELLS:
    for B in CELLS:
        if A == B: continue
        common = set(Y[A]) & set(Y[B])
        eiA, eiB = P[(A, "EpiInsula")], P[(B, "EpiInsula")]
        for k in common:
            ch, p = k
            if Y[A][k] > -1.7: continue
            if Y[A][k] != wmin(Y[A], ch, p): continue
            if wmin(Y[B], ch, p) < FLAT: continue
            if not (eiA.get(k, 0) < -1.1 and eiB.get(k, 0) > -0.3): continue  # EpiInsula correct
            # no competitor gets BOTH right (boundary in A + flat in B)
            comp_correct = [m for m in COMPET
                            if P[(A, m)].get(k, 0) < CALL and P[(B, m)].get(k, 9) > FLAT]
            if comp_correct: continue
            chrom = f"chr{ch+1}"; c = p + BIN // 2
            body = inside_body(chrom, c)
            if body: continue                    # skip deep mid-body
            nb = neighbors(chrom, c)
            marker = next((f"{nm}({d})" for nm, d in nb if nm in MARKERS[A] and abs(d) <= 80), None)
            rows.append(dict(A=A, B=B, chrom=chrom, pos=p, A_meas=round(Y[A][k], 2),
                             B_meas=round(wmin(Y[B], ch, p), 2), Epi=round(eiA[k], 2),
                             B_epi=round(eiB.get(k, 0), 2),
                             comp_best=round(max(P[(A, m)].get(k, 0) for m in COMPET), 2),
                             marker=marker or "-", near=",".join(f"{nm}({d})" for nm, d in nb[:4])))

# biology first (marker hit), then binary cleanliness, then EpiInsula strength
rows.sort(key=lambda r: (r["marker"] == "-", r["A_meas"] - r["B_meas"], r["Epi"]))
mk = [r for r in rows if r["marker"] != "-"]
print(f"\nonly-EpiInsula (EpiTADformer excluded) clean-binary candidates: {len(rows)}  | near a marker gene: {len(mk)}\n")
hdr = ["A", "B", "chrom", "pos", "A_meas", "B_meas", "Epi", "B_epi", "comp_best", "marker", "near"]
print("=== MARKER-GENE candidates (biology-first) ===")
print("  ".join(hdr))
for r in mk[:25]:
    print("  ".join(str(r[h]) for h in hdr))
print("\n=== top non-marker (by binary cleanliness) ===")
for r in [r for r in rows if r["marker"] == "-"][:12]:
    print("  ".join(str(r[h]) for h in hdr))
with open(f"{ROOT}/results/deepis_direct/fig7_marker_candidates.tsv", "w") as fh:
    w = csv.DictWriter(fh, fieldnames=hdr, delimiter="\t"); w.writeheader()
    for r in rows: w.writerow(r)
print(f"\nwrote {len(rows)} -> results/deepis_direct/fig7_marker_candidates.tsv")
