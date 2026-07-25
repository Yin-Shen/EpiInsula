"""Interpretability recompute on the cross-validation lane (five-fold
outputs for figure panels C-H). Runs the SAME in-silico input probes on the CLEAN
5-fold outer-CV checkpoints (CLEAN_OOF_F{f}_{cell}_seed{s}, input_scaling=train_robust)
instead of the legacy FINAL_/legacy_h5 models, so C-H share provenance with the clean
A/B panels. Pure inference-time input manipulation; no retraining.

Probes (dIS in raw IS units, de-standardised per fold; center +/-20 kb window):
  dose        : scale central CTCF or RAD21 by {0,0.5,1.5,2.0}
  transplant  : replace centre with a real strong (top-decile) vs weak (bottom-decile) donor
  nonlin      : dIS(2x CTCF & 2x RAD21) vs dIS(2x CTCF)+dIS(2x RAD21)  -> interaction
  cond_rad21  : RAD21 dose-2x effect at HIGH-CTCF vs LOW-CTCF loci, and with CTCF intact vs zeroed
Per-locus dIS arrays are pooled over folds so bootstrap CIs can be computed downstream.

Usage: PYTHONPATH="$EPIINSULA_ROOT" python3 scripts/deepis_direct/interp_clean_recompute.py [--seeds 42]
"""
from __future__ import annotations

import os
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
from scripts.deepis_direct import fig7_transfer_matrix as tmx  # build_target_fold, load_model, FOLDS, CELLS, SEEDS, DEVICE, BATCH
from src.deepis_direct.data import EPI_NAMES

OUT = ROOT / "results/deepis_direct/fig7"
TIDY = ROOT / "results/deepis_direct/revision/tidy"
CELL_LABEL = {"h1hesc": "H1-hESC", "gm12878": "GM12878", "imr90": "IMR-90", "k562": "K562"}
TRACKS = {"CTCF": EPI_NAMES.index("CTCF"), "RAD21": EPI_NAMES.index("RAD21")}   # 1, 5
FACTORS = [0.0, 0.5, 1.5, 2.0]
HALF = 20          # +-20 kb central window (bins)
N = 1500           # loci sampled per fold
BATCH = 128        # inference-only; small to co-exist with the running ablation on-GPU


@torch.inference_mode()
def _pred_raw(model, x, ymean, ystd):
    out = np.empty(x.shape[0], np.float64)
    for s in range(0, x.shape[0], BATCH):
        xb = torch.from_numpy(x[s:s + min(BATCH, x.shape[0] - s)]).to(tmx.DEVICE)
        out[s:s + xb.shape[0]] = model(xb).float().cpu().numpy()
    return out * ystd + ymean          # raw IS units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(tmx.SEEDS))
    ap.add_argument("--cells", nargs="+", default=list(tmx.CELLS))
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)

    dose_rows, transplant_rows, nonlin_rows, cond_rows = [], [], [], []
    per_locus = {}   # cell -> {'dose':{track:{f:[arr]}}, 'transplant':{track:[arr]}, ...}

    for cell in args.cells:
        acc_dose = {t: {f: [] for f in FACTORS} for t in TRACKS}
        acc_tp = {t: [] for t in TRACKS}          # per-locus (strong-weak)
        acc_nl = []                                # per (fold,seed) interaction scalar
        acc_cond = {"high": [], "low": [], "intact": [], "noctcf": []}  # per-locus RAD21 2x dIS
        for fold in sorted(tmx.FOLDS):
            bundle = tmx.build_target_fold(cell, fold)
            ds = bundle.test
            x = np.asarray(ds.x, dtype=np.float32)
            ymean = float(bundle.standardizer.mean[cell]); ystdv = float(bundle.standardizer.std[cell])
            if x.shape[0] > N:
                sel = rng.choice(x.shape[0], size=N, replace=False)
                x = x[sel]
            L = x.shape[2]; c = L // 2; cw = slice(c - HALF, c + HALF)
            # donor pools + CTCF strata (per fold, on this fold's loci)
            ctcf_ch = TRACKS["CTCF"]; rad_ch = TRACKS["RAD21"]
            donors = {}
            for tname, ch in TRACKS.items():
                cmean = x[:, ch, cw].mean(axis=1)
                hi = np.nonzero(cmean >= np.quantile(cmean, 0.9))[0]
                lo = np.nonzero(cmean <= np.quantile(cmean, 0.1))[0]
                donors[tname] = (x[hi][:, ch, cw].copy(), x[lo][:, ch, cw].copy())
            cctcf = x[:, ctcf_ch, cw].mean(axis=1)
            hi_ctcf = cctcf >= np.quantile(cctcf, 0.75)
            lo_ctcf = cctcf <= np.quantile(cctcf, 0.25)
            for seed in args.seeds:
                ck = tmx.ckpt_path(cell, fold, seed)
                if not ck.exists():
                    continue
                model = tmx.load_model(cell, fold, seed)
                base = _pred_raw(model, x, ymean, ystdv)
                dvals = {}
                for tname, ch in TRACKS.items():
                    for f in FACTORS:
                        x2 = x.copy(); x2[:, ch, cw] *= f
                        dloc = _pred_raw(model, x2, ymean, ystdv) - base     # per-locus dIS
                        acc_dose[tname][f].append(dloc)
                        if f == 2.0:
                            dvals[tname] = dloc
                # nonlinearity (2x CTCF & 2x RAD21 jointly)
                xj = x.copy(); xj[:, ctcf_ch, cw] *= 2.0; xj[:, rad_ch, cw] *= 2.0
                dj = _pred_raw(model, xj, ymean, ystdv) - base
                inter = float(np.mean(dj) - (np.mean(dvals["CTCF"]) + np.mean(dvals["RAD21"])))
                acc_nl.append({"ctcf": float(np.mean(dvals["CTCF"])), "rad21": float(np.mean(dvals["RAD21"])),
                               "joint": float(np.mean(dj)), "interaction": inter})
                # on-manifold transplant (strong - weak donor)
                for tname, ch in TRACKS.items():
                    hi_d, lo_d = donors[tname]
                    xh = x.copy(); xl = x.copy()
                    xh[:, ch, cw] = hi_d[rng.integers(0, len(hi_d), x.shape[0])]
                    xl[:, ch, cw] = lo_d[rng.integers(0, len(lo_d), x.shape[0])]
                    acc_tp[tname].append(_pred_raw(model, xh, ymean, ystdv) - _pred_raw(model, xl, ymean, ystdv))
                # conditional: RAD21 2x effect at high/low CTCF, and with CTCF intact vs zeroed
                rad2 = dvals["RAD21"]                                    # per-locus RAD21 2x dIS (CTCF intact)
                acc_cond["high"].append(rad2[hi_ctcf]); acc_cond["low"].append(rad2[lo_ctcf])
                acc_cond["intact"].append(rad2)
                xz = x.copy(); xz[:, ctcf_ch, cw] = 0.0
                bz = _pred_raw(model, xz, ymean, ystdv)
                xzr = xz.copy(); xzr[:, rad_ch, cw] *= 2.0
                acc_cond["noctcf"].append(_pred_raw(model, xzr, ymean, ystdv) - bz)
                del model
            torch.cuda.empty_cache()
            print(f"[{cell} fold{fold}] done n={x.shape[0]}", flush=True)

        # ---- aggregate (mean +- s.d. across pooled loci) + stash per-locus ----
        def agg(arrs):
            v = np.concatenate(arrs) if arrs else np.array([0.0])
            return float(v.mean()), float(v.std())
        for tname in TRACKS:
            for f in FACTORS:
                m, sd = agg(acc_dose[tname][f]); dose_rows.append([CELL_LABEL[cell], tname, f, round(m, 4), round(sd, 4)])
            m, sd = agg(acc_tp[tname]); transplant_rows.append([CELL_LABEL[cell], tname, round(m, 4), round(sd, 4)])
        ic = np.array([d["interaction"] for d in acc_nl]); cf = np.mean([d["ctcf"] for d in acc_nl]); rd = np.mean([d["rad21"] for d in acc_nl]); jt = np.mean([d["joint"] for d in acc_nl])
        nonlin_rows.append([CELL_LABEL[cell], round(cf, 4), round(rd, 4), round(cf + rd, 4), round(jt, 4), round(float(ic.mean()), 4), round(float(ic.std()), 4)])
        hm, hs = agg(acc_cond["high"]); lm, ls = agg(acc_cond["low"]); im, isd = agg(acc_cond["intact"]); nm, ns = agg(acc_cond["noctcf"])
        cond_rows.append([CELL_LABEL[cell], round(hm, 4), round(lm, 4), round(im, 4), round(nm, 4), round(hs, 4), round(ls, 4), round(isd, 4), round(ns, 4)])
        # per-locus dump for bootstrap CI
        np.savez_compressed(OUT / f"interp_perlocus_{cell}.npz",
                            **{f"dose_{t}_{f}": np.concatenate(acc_dose[t][f]) for t in TRACKS for f in FACTORS},
                            **{f"tp_{t}": np.concatenate(acc_tp[t]) for t in TRACKS},
                            cond_high=np.concatenate(acc_cond["high"]), cond_low=np.concatenate(acc_cond["low"]),
                            cond_intact=np.concatenate(acc_cond["intact"]), cond_noctcf=np.concatenate(acc_cond["noctcf"]),
                            interaction=ic)
        print(f"{cell:9s} CLEAN 2x: CTCF {dose_rows[-2][3] if dose_rows else 0}  RAD21 {[r for r in dose_rows if r[0]==CELL_LABEL[cell] and r[1]=='RAD21' and r[2]==2.0][0][3]}"
              f" | interaction {round(float(ic.mean()),3)}", flush=True)

    _w = lambda name, rows, header: (lambda f: (csv.writer(f).writerow(header), csv.writer(f).writerows(rows)))(open(OUT / name, "w", newline=""))
    _w("interp_dose_clean.csv", dose_rows, ["cell", "track", "factor", "dIS", "std"])
    _w("interp_transplant_clean.csv", transplant_rows, ["cell", "track", "strong_minus_weak_dIS", "std"])
    _w("interp_nonlin_clean.csv", nonlin_rows, ["cell", "ctcf", "rad21", "sum", "joint", "interaction", "interaction_std"])
    _w("interp_cond_rad21_clean.csv", cond_rows, ["cell", "rad21_highCTCF", "rad21_lowCTCF", "rad21_CTCFintact", "rad21_CTCFzeroed", "sd_high", "sd_low", "sd_intact", "sd_noctcf"])
    print("[written] clean interp CSVs + per-locus npz in", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
