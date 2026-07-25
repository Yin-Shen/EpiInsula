#!/usr/bin/env python
"""Fig2 data prep (clean full-autosome OOF only).

Reconstructs raw-IS predictions from CLEAN_OOF_* npz, verifies pooled seedwise +
3-seed ensemble Pearson against clean_outer_cv/clean_oof_analysis.json (raw_is),
and writes tidy CSVs for the R panels plus measured/predicted bigWigs for the
pyGenomeTracks browser panel.

Run with the pgt env python (numpy + scipy + pyBigWig):
  $PGT_PYTHON fig2_prep.py
"""

import os
from pathlib import Path
import os, json
import numpy as np
from scipy.stats import pearsonr
import pyBigWig

ROOT = os.environ.get("EPIINSULA_ROOT", str(Path(__file__).resolve().parents[3]))
RESDIR = os.path.join(ROOT, "results/deepis_direct")
ANALYSIS = os.path.join(RESDIR, "clean_outer_cv/clean_oof_analysis.json")
OUTDIR = os.path.join(ROOT, "figures/main_v3_R/fig2_data")
os.makedirs(OUTDIR, exist_ok=True)

CELLS = ["h1hesc", "gm12878", "imr90", "k562"]
SEEDS = [42, 13, 99]
LABEL = {"h1hesc": "H1-hESC", "gm12878": "GM12878", "imr90": "IMR-90", "k562": "K562"}
CHR12_LEN = 133275309  # hg38 chr12

def load_seed(cell, seed):
    P, Y, C, X = [], [], [], []
    for f in range(5):
        base = os.path.join(RESDIR, f"CLEAN_OOF_F{f}_{cell}_seed{seed}")
        d = np.load(os.path.join(base, "test_predictions.npz"))
        s = json.load(open(os.path.join(base, "summary.json")))
        m = s["y_standardizer"]["mean"][cell]
        sd = s["y_standardizer"]["std"][cell]
        P.append(d["pred_std"] * sd + m)
        Y.append(d["y_raw"].astype(float))
        C.append(d["chrom"].astype(int))
        X.append(d["pos"].astype(np.int64))
    return (np.concatenate(P), np.concatenate(Y),
            np.concatenate(C), np.concatenate(X))

def load_cell(cell):
    preds = {}
    ref_c = ref_x = y = None
    for seed in SEEDS:
        p, yy, c, x = load_seed(cell, seed)
        if ref_c is None:
            ref_c, ref_x, y = c, x, yy
        else:
            assert np.array_equal(c, ref_c) and np.array_equal(x, ref_x), cell
        preds[seed] = p
    ens = np.mean([preds[s] for s in SEEDS], axis=0)
    return dict(preds=preds, ens=ens, y=y, chrom=ref_c, pos=ref_x)

print("loading clean OOF ...")
DATA = {c: load_cell(c) for c in CELLS}
AN = json.load(open(ANALYSIS))["raw_is"]

print("verify npz pooled OOF vs clean_oof_analysis.json (raw_is):")
for c in CELLS:
    for s in SEEDS:
        r = pearsonr(DATA[c]["preds"][s], DATA[c]["y"])[0]
        ref = AN[c]["seedwise"][str(s)]["pearson"]
        assert abs(r - ref) < 1e-6, (c, s, r, ref)
    re = pearsonr(DATA[c]["ens"], DATA[c]["y"])[0]
    refe = AN[c]["ensemble"]["pearson"]
    assert abs(re - refe) < 1e-6, (c, re, refe)
    print(f"  {LABEL[c]:9s} seeds {[round(AN[c]['seedwise'][str(s)]['pearson'],4) for s in SEEDS]}"
          f"  ensemble {refe:.4f}  n={len(DATA[c]['y'])}  OK")

# ---- Panel A: seedwise + ensemble Pearson (long) ---------------------------
with open(os.path.join(OUTDIR, "panelA.csv"), "w") as fh:
    fh.write("cell,kind,seed,pearson\n")
    for c in CELLS:
        for s in SEEDS:
            fh.write(f"{LABEL[c]},seed,{s},{AN[c]['seedwise'][str(s)]['pearson']:.6f}\n")
        fh.write(f"{LABEL[c]},ensemble,ens,{AN[c]['ensemble']['pearson']:.6f}\n")

# ---- Panel B: per-chromosome ensemble Pearson (chr1..22) -------------------
with open(os.path.join(OUTDIR, "panelB.csv"), "w") as fh:
    fh.write("cell,chrom,pearson\n")
    for c in CELLS:
        d = DATA[c]
        for ch in range(22):
            m = d["chrom"] == ch
            if m.sum() > 2:
                # seedwise-mean (primary estimand), NOT the 3-seed ensemble
                r = float(np.mean([pearsonr(d["preds"][s][m], d["y"][m])[0] for s in SEEDS]))
                fh.write(f"{LABEL[c]},{ch+1},{r:.6f}\n")

# ---- Panel C: H1-hESC ensemble predicted vs measured ----------------------
CSCELL = "h1hesc"
d = DATA[CSCELL]
# density cloud = representative seed 42; headline r/slope = 3-seed (seedwise) mean,
# the declared primary estimand — consistent with Fig3/Fig6, NOT the ensemble.
pr, yy = d["preds"][42], d["y"]
r = float(np.mean([pearsonr(d["preds"][s], yy)[0] for s in SEEDS]))
_sl = [np.polyfit(d["preds"][s], yy, 1) for s in SEEDS]
slope = float(np.mean([a for a, _ in _sl])); intercept = float(np.mean([b for _, b in _sl]))
r2_id = 1.0 - np.sum((yy - pr) ** 2) / np.sum((yy - yy.mean()) ** 2)
np.savetxt(os.path.join(OUTDIR, "panelC_h1hesc.csv"),
           np.column_stack([pr, yy]), fmt="%.5f", delimiter=",",
           header="pred,meas", comments="")
with open(os.path.join(OUTDIR, "panelC_stats.json"), "w") as fh:
    json.dump(dict(cell=LABEL[CSCELL], pearson=r, r2_identity=r2_id,
                   slope=slope, intercept=intercept, n=int(len(pr)),
                   lo=float(min(pr.min(), yy.min())),
                   hi=float(max(pr.max(), yy.max()))), fh, indent=1)
print(f"panelC {LABEL[CSCELL]}: r={r:.4f} R2_id={r2_id:.4f} slope={slope:.3f} n={len(pr)}")

# ---- Panel C (all cells): predicted vs measured for every cell -------------
allrows = []
cstats = {}
for c in CELLS:
    dd = DATA[c]
    p, ymv = dd["preds"][42], dd["y"]                    # representative seed 42 cloud
    rr = float(np.mean([pearsonr(dd["preds"][s], ymv)[0] for s in SEEDS]))   # 3-seed mean
    r2 = 1.0 - np.sum((ymv - p) ** 2) / np.sum((ymv - ymv.mean()) ** 2)
    _sl = [np.polyfit(dd["preds"][s], ymv, 1) for s in SEEDS]
    sl = float(np.mean([a for a, _ in _sl])); ic = float(np.mean([b for _, b in _sl]))
    cstats[LABEL[c]] = dict(pearson=float(rr), r2_identity=float(r2),
                            slope=float(sl), n=int(len(p)))
    for a, b in zip(p, ymv):
        allrows.append((LABEL[c], a, b))
with open(os.path.join(OUTDIR, "panelC_all.csv"), "w") as fh:
    fh.write("cell,pred,meas\n")
    for cell, a, b in allrows:
        fh.write(f"{cell},{a:.5f},{b:.5f}\n")
json.dump(cstats, open(os.path.join(OUTDIR, "panelC_all_stats.json"), "w"), indent=1)
print("panelC_all:", {k: round(v['pearson'], 3) for k, v in cstats.items()})

# ---- Panel D: H1-hESC chr12 7-13 Mb measured/predicted bigWigs -------------
BC = "h1hesc"; BCHR0 = 11; START, END = 7_000_000, 13_000_000
db = DATA[BC]
sel = (db["chrom"] == BCHR0) & (db["pos"] >= START) & (db["pos"] < END)
xpos = db["pos"][sel]
o = np.argsort(xpos)
xpos = xpos[o].astype(int)
ym = db["y"][sel][o].astype(float)
pm = db["ens"][sel][o].astype(float)
r_reg = pearsonr(pm, ym)[0]
STEP = 10000
for tag, vals in (("measured", ym), ("predicted", pm)):
    bw = pyBigWig.open(os.path.join(OUTDIR, f"panelD_{tag}.bw"), "w")
    bw.addHeader([("chr12", CHR12_LEN)])
    starts = xpos.tolist()
    ends = [min(s + STEP, CHR12_LEN) for s in starts]
    bw.addEntries(["chr12"] * len(starts), starts, ends=ends,
                  values=[float(v) for v in vals])
    bw.close()
with open(os.path.join(OUTDIR, "panelD_meta.json"), "w") as fh:
    json.dump(dict(cell=LABEL[BC], chrom="chr12", start=START, end=END,
                   region_pearson=float(r_reg), n=int(sel.sum()),
                   ymin=float(min(ym.min(), pm.min())),
                   ymax=float(max(ym.max(), pm.max()))), fh, indent=1)
print(f"panelD {LABEL[BC]} chr12:{START/1e6:.0f}-{END/1e6:.0f}Mb  region r={r_reg:.4f} n={sel.sum()}")
print("wrote:", os.listdir(OUTDIR))
