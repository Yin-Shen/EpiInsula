#!/usr/bin/env python3
"""Reduce the cross-cell transfer results into the four Fig 6 panel tables.

Estimand (identical to the main benchmark tables): every Pearson r is computed
per seed by pooling the five outer-CV test folds into one vector, and is then
averaged over the three seeds {42, 13, 99}; the reported sd is the spread across
those three seed-level values (population sd, ddof = 0). No prediction averaging
across seeds is used anywhere in this reduction.

Inputs (produced by the transfer campaign scripts in this directory)
    fig7_transfer/transfer_matrix_choiceB.json  fig7_transfer_matrix.py
        4x4 zero-shot source-model x target-cell matrix, target-own input scaler;
        the diagonal is the within-cell reference.
    fig7_transfer/transfer_matrix_adabn.json    fig7_adabn.py
        the same matrix after zero-label BatchNorm recalibration on the target.
    fig7_transfer/is_similarity.json            fig7_transfer_matrix.py
        pairwise Pearson r between the MEASURED insulation scores of two cell
        types; the model-free bound on any label-free cross-cell method.
    FS_ft_<src>2<tgt>_k<budget>_F<fold>_seed<seed>/test_predictions.npz  and
    FS_scratch_<tgt>_k<budget>_F<fold>_seed<seed>/test_predictions.npz
                                                fig7_fewshot.py
        the few-shot campaign: warm-started fine-tuning from the best zero-shot
        source, and from-scratch training at the same target-label budget.

Outputs (read by figures_v3_R/fig6_transfer.R)
    fig7/panelA_matrix.csv    transfer matrix, one row per source x target
    fig7/panelB_adabn.csv     mean transfer-in per target, before / after AdaBN
    fig7/panelC_fewshot.csv   label-budget curve per target, both arms
    fig7/ceiling.csv          transfer-in, conservation bound and within-cell r

Usage
    PYTHONPATH="$EPIINSULA_ROOT" python3 scripts/deepis_direct/fig6_prep_transfer_csv.py
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
RES = ROOT / "results/deepis_direct"
SRC = RES / "fig7_transfer"
OUT = RES / "fig7"

CELLS = ["h1hesc", "gm12878", "imr90", "k562"]
LBL = {"h1hesc": "H1-hESC", "gm12878": "GM12878", "imr90": "IMR-90", "k562": "K562"}
SEEDS = [42, 13, 99]
FOLDS = list(range(5))
BUDGETS = [0.005, 0.01, 0.05, 0.25]
ND = 3  # decimals written to the panel tables


def budget_token(k: float) -> str:
    """0.005 -> '0p5', 0.01 -> '1', 0.05 -> '5', 0.25 -> '25' (percent of target labels)."""
    return f"{k * 100:g}".replace(".", "p")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def seed_values(entry: dict) -> list:
    """Per-seed pooled Pearson values of one matrix cell, in fixed seed order."""
    return [float(entry["per_seed"][str(s)]) for s in SEEDS]


def mean_sd(values) -> tuple:
    v = np.asarray(values, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=0))


def pearson(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def pooled_by_seed(tag_of_fold) -> tuple:
    """Per-seed Pearson over the five test folds pooled into one vector.

    tag_of_fold(fold) -> run directory name. Returns (values_per_seed, missing)
    where missing lists the run directories whose predictions are absent.
    """
    values, missing = [], []
    for seed in SEEDS:
        preds, obs = [], []
        for fold in FOLDS:
            npz = RES / f"{tag_of_fold(fold)}_seed{seed}" / "test_predictions.npz"
            if not npz.exists():
                missing.append(npz.parent.name)
                continue
            z = np.load(npz)
            preds.append(z["pred_std"].astype(np.float64))
            obs.append(z["y_std"].astype(np.float64))
        if len(preds) == len(FOLDS):
            values.append(pearson(np.concatenate(preds), np.concatenate(obs)))
    return values, missing


def best_zero_shot_source(matrix: dict) -> dict:
    """target -> source cell with the highest zero-shot transfer into it."""
    best = {}
    for tgt in CELLS:
        cand = [(src, matrix[src][tgt]["pearson_mean"]) for src in CELLS if src != tgt]
        best[tgt] = max(cand, key=lambda kv: kv[1])[0]
    return best


def write_csv(path: Path, header: list, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {path}  ({len(rows)} rows)")


def main() -> int:
    zero = read_json(SRC / "transfer_matrix_choiceB.json")["matrix_rows_source_cols_target"]
    adabn = read_json(SRC / "transfer_matrix_adabn.json")["matrix_rows_source_cols_target"]
    sim = read_json(SRC / "is_similarity.json")

    conservation = round(float(sim["off_diag_mean"]), ND)

    # ---------------------------------------------------------------- panel A --
    rows = []
    for src in CELLS:
        for tgt in CELLS:
            r, _ = mean_sd(seed_values(zero[src][tgt]))
            rows.append([src, tgt, LBL[src], LBL[tgt], round(r, ND), int(src == tgt)])
    write_csv(OUT / "panelA_matrix.csv",
              ["source", "target", "source_lbl", "target_lbl", "pearson", "is_diag"], rows)

    # ---------------------------------------------------------------- panel B --
    # transfer-in = mean over the three non-self source models applied to a target.
    transfer_in, adabn_in, within = {}, {}, {}
    for tgt in CELLS:
        transfer_in[tgt] = float(np.mean([mean_sd(seed_values(zero[s][tgt]))[0]
                                          for s in CELLS if s != tgt]))
        adabn_in[tgt] = float(np.mean([mean_sd(seed_values(adabn[s][tgt]))[0]
                                       for s in CELLS if s != tgt]))
        within[tgt] = mean_sd(seed_values(zero[tgt][tgt]))[0]

    rows = [[tgt, LBL[tgt], round(transfer_in[tgt], ND), round(adabn_in[tgt], ND),
             round(within[tgt], ND), conservation] for tgt in CELLS]
    write_csv(OUT / "panelB_adabn.csv",
              ["target", "target_lbl", "zero_shot", "adabn", "within", "conservation"], rows)

    # ---------------------------------------------------------------- ceiling --
    # Per-cell conservation bound = mean measured-IS similarity to the other three cells.
    rows = []
    for tgt in CELLS:
        ceiling = float(np.mean([v for k, v in sim["pairwise"].items() if tgt in k.split("|")]))
        t3, c3, w3 = round(transfer_in[tgt], ND), round(ceiling, ND), round(within[tgt], ND)
        rows.append([LBL[tgt], t3, c3, w3, round(c3 - t3, ND)])
    write_csv(OUT / "ceiling.csv",
              ["cell", "transfer", "ceiling", "within", "gap_below_ceiling"], rows)

    # ---------------------------------------------------------------- panel C --
    source_of = best_zero_shot_source(zero)
    rows, missing_all = [], []
    for tgt in CELLS:
        src = source_of[tgt]
        z_mean, z_sd = mean_sd(seed_values(zero[src][tgt]))
        base = [tgt, LBL[tgt], src]
        tail = [round(within[tgt], ND), conservation]
        # budget 0: both arms start from the zero-shot transfer of the same source model
        for arm in ("finetune", "scratch"):
            rows.append(base + [0.0, arm, round(z_mean, ND), round(z_sd, ND)] + tail)
        for k in BUDGETS:
            tok = budget_token(k)
            for arm, tag in (("finetune", f"FS_ft_{src}2{tgt}_k{tok}_F%d"),
                             ("scratch", f"FS_scratch_{tgt}_k{tok}_F%d")):
                vals, missing = pooled_by_seed(lambda f, t=tag: t % f)
                missing_all.extend(missing)
                if len(vals) != len(SEEDS):
                    continue
                m, s = mean_sd(vals)
                rows.append(base + [float(k * 100), arm, round(m, ND), round(s, ND)] + tail)

    expected = len(CELLS) * (2 + 2 * len(BUDGETS))
    if len(rows) != expected:
        print(f"\npanelC_fewshot.csv NOT written: {len(rows)}/{expected} rows available.")
        print(f"{len(set(missing_all))} few-shot run directories have no test_predictions.npz, "
              f"e.g. {sorted(set(missing_all))[:3]}")
        print("Regenerate them with scripts/deepis_direct/fig7_fewshot.py --execute "
              "(4 targets x 4 budgets x 2 arms x 5 folds x 3 seeds), then rerun this script.")
        return 1
    write_csv(OUT / "panelC_fewshot.csv",
              ["target", "target_lbl", "source", "budget_pct", "arm", "pearson", "sd",
               "within", "conservation"], rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
