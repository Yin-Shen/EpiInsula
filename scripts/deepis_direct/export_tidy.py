"""Export the revision result JSONs to tidy CSVs for the R (ggplot2) figure pipeline.

Language-agnostic hand-off: R reads these CSVs instead of parsing nested JSON, so
the plotting layer cannot silently mis-key a field. No new numbers are computed
here -- pure reshaping of the already-verified JSONs under results/deepis_direct/.

Run: python3 scripts/deepis_direct/export_tidy.py
"""
from __future__ import annotations

import os

import csv
import sys
import json
from pathlib import Path

RES = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2])) / "results/deepis_direct"
RJ = RES / "revision"
TIDY = RJ / "tidy"
TIDY.mkdir(parents=True, exist_ok=True)
CELLS = ("h1hesc", "gm12878", "imr90", "k562")
CELL_LABEL = {"h1hesc": "H1-hESC", "gm12878": "GM12878", "imr90": "IMR-90", "k562": "K562"}
SEEDS = (42, 13, 99)


def _w(name, rows, header):
    with open(TIDY / name, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)
    return len(rows)


def load(p):
    return json.loads((RES / p).read_text()) if (RES / p).exists() else None


def _ablation_only():
    """Write only revision/tidy/ablation.csv -- the input Supplementary Figure S3 reads."""
    AB = load("revision/channel_ablation.json")
    if AB is None:
        raise SystemExit(
            "missing results/deepis_direct/revision/channel_ablation.json; run\n"
            "  bash    scripts/deepis_direct/run_final_split.sh        (reference runs)\n"
            "  bash    scripts/deepis_direct/run_channel_ablation.sh   (ablated runs)\n"
            "  python3 scripts/deepis_direct/analyze_channel_ablation_deviation.py\n"
            "  python3 scripts/deepis_direct/aggregate_channel_ablation.py")
    rows = []
    for c in CELLS:
        cb = AB["cells"][c]
        for tag, lab in (("CTCFout", "drop CTCF"), ("RAD21out", "drop RAD21"),
                         ("ATACout", "drop ATAC"), ("histonesout", "drop histones")):
            e = cb.get(tag, {})
            rows.append([CELL_LABEL[c], lab, e.get("delta_vs_full", ""), e.get("std", ""),
                         e.get("n_seeds", 0)])
    n = _w("ablation.csv", rows, ["cell", "drop", "delta", "std", "n_seeds"])
    print(f"tidy CSVs written to {TIDY}\n  ablation.csv: {n} rows")
    return 0


REVISION_INPUTS = (
    "revision/metrics_table.json", "revision/stats_paired.json",
    "revision/event_eval.json", "revision/cost_table.json",
    "revision/error_stratification.json",
)


def main():
    if "--only-ablation" in sys.argv:
        return _ablation_only()
    absent = [p for p in REVISION_INPUTS if load(p) is None]
    if absent:
        raise SystemExit(
            "export_tidy needs analyses that are outside this package: "
            + ", ".join(absent) + ".\n"
            "Run with --only-ablation to write revision/tidy/ablation.csv, which is the\n"
            "only export the shipped chain produces and the input Supplementary Figure S3 reads.")
    written = {}
    M = load("revision/metrics_table.json")
    # metrics_long: cell, predictor, metric, value, std(optional)
    rows = []
    metric_keys = ["pearson", "spearman", "rmse", "mae", "r2", "calib_slope", "calib_intercept"]
    for c in CELLS:
        mm = M[c]["main"]["seed_mean"]; ms = M[c]["main"]["seed_std"]
        for k in metric_keys:
            rows.append([CELL_LABEL[c], "EpiInsula", k, mm[k], ms.get(k, "")])
        for pred in ("ridge_ctcf", "ridge_6track", "xgboost_6track", "persistence", "mean"):
            for k in metric_keys:
                rows.append([CELL_LABEL[c], pred, k, M[c][pred].get(k, ""), ""])
    written["metrics_long.csv"] = _w("metrics_long.csv", rows, ["cell", "predictor", "metric", "value", "std"])

    S = load("revision/stats_paired.json")
    rows = []
    for c in CELLS:
        gv = S["cells"][c]["gain_vs_baseline"]
        H = S["holm_over_baselines_x_cells"]
        for base in ("ridge_ctcf", "ridge_6track", "xgboost_6track", "persistence"):
            g50 = gv[base]["ci_by_block_len"]["50"]
            holm = H.get(f"{c}::{base}", {})
            rows.append([CELL_LABEL[c], base, g50["gain"], g50["ci95"][0], g50["ci95"][1],
                         g50["excludes_zero"], holm.get("p_holm", ""), holm.get("p_raw", "")])
    written["gains.csv"] = _w("gains.csv", rows,
                              ["cell", "baseline", "gain", "ci_lo", "ci_hi", "excl0", "holm_p", "raw_p"])
    # abs pearson CI per predictor
    rows = []
    for c in CELLS:
        for pred, d in S["cells"][c]["abs_pearson_ci"].items():
            rows.append([CELL_LABEL[c], pred, d["pearson"], d["ci95"][0], d["ci95"][1]])
    written["abs_pearson_ci.csv"] = _w("abs_pearson_ci.csv", rows, ["cell", "predictor", "pearson", "ci_lo", "ci_hi"])

    AB = load("revision/channel_ablation.json")
    rows = []
    for c in CELLS:
        cb = AB["cells"][c]
        for tag, lab in (("CTCFout", "drop CTCF"), ("RAD21out", "drop RAD21"),
                         ("ATACout", "drop ATAC"), ("histonesout", "drop histones")):
            e = cb.get(tag, {})
            rows.append([CELL_LABEL[c], lab, e.get("delta_vs_full", ""), e.get("std", ""),
                         e.get("n_seeds", 0)])
    written["ablation.csv"] = _w("ablation.csv", rows, ["cell", "drop", "delta", "std", "n_seeds"])

    EV = load("revision/event_eval.json")
    rows_tol, rows_pr = [], []
    pmap = {"main": "EpiInsula", "ridge_ctcf": "ridge_ctcf",
            "ridge_6track": "ridge_6track", "xgboost_6track": "xgboost_6track"}
    for c in CELLS:
        for pk, plab in pmap.items():
            e = EV["cells"][c][pk]
            for tolk, v in e["test_by_tolerance"].items():
                tol = int(tolk.replace("tol_", "").replace("kb", ""))
                rows_tol.append([CELL_LABEL[c], plab, tol, v["precision"], v["recall"], v["f1"]])
            for pt in e["pr_curve_tol10kb"]:
                rows_pr.append([CELL_LABEL[c], plab, pt["prominence"], pt["precision"], pt["recall"], pt["f1"]])
    written["event_tol.csv"] = _w("event_tol.csv", rows_tol, ["cell", "predictor", "tol_kb", "precision", "recall", "f1"])
    written["event_pr.csv"] = _w("event_pr.csv", rows_pr, ["cell", "predictor", "prominence", "precision", "recall", "f1"])

    CO = load("revision/cost_table.json")
    rows = []
    for name, r in CO["models"].items():
        if "error" in r:
            continue
        fl = r["flops"].get("gflops_2xmacs") or r["flops"].get("gflops") or ""
        lat = r.get("latency_gpu", r["latency_cpu"])
        rows.append([r.get("label", name), name, r["params"], fl, lat.get("ms_per_batch", ""),
                     "approx" if r["flops"].get("note") or name in ("tcn", "mlp") else "thop"])
    written["cost.csv"] = _w("cost.csv", rows, ["label", "key", "params", "gflops", "ms_per_batch", "flops_src"])

    ER = load("revision/error_stratification.json")
    rows = []
    for c in CELLS:
        for k, v in ER[c]["by_IS_quintile"].items():
            rows.append([CELL_LABEL[c], "IS_quintile", k, v["mae"], v["pearson"], v["n"]])
        for k, v in ER[c]["by_chrom"].items():
            rows.append([CELL_LABEL[c], "chrom", k, v["mae"], v["pearson"], v["n"]])
    written["error_strat.csv"] = _w("error_strat.csv", rows, ["cell", "type", "stratum", "mae", "pearson", "n"])

    NZ = load("revision/noise_robustness.json")
    if NZ:
        rows = []
        for c in CELLS:
            for lv, v in NZ["cells"][c]["levels"].items():
                rows.append([CELL_LABEL[c], float(lv), v["pearson_vs_y"], v["pearson_vs_clean_pred"]])
        written["noise.csv"] = _w("noise.csv", rows, ["cell", "level", "pearson_vs_y", "pearson_vs_clean"])

    CS = load("cell_specificity.json")
    if CS and isinstance(CS.get("cells"), dict):
        rows = []
        for c, r in CS["cells"].items():
            ci = r.get("dev_skill_ci95") or ["", ""]
            rows.append([CELL_LABEL.get(str(c).lower(), str(c)), r.get("dev_skill", ""),
                         ci[0], ci[1], r.get("sign_agreement_top25pct", "")])
        written["cellspec.csv"] = _w("cellspec.csv", rows,
                                     ["cell", "dev_skill", "ci_lo", "ci_hi", "sign_agreement"])

    WS = load("window_sweep_analysis_win1m.json")
    if WS and isinstance(WS.get("per_cell_window"), dict):
        rows = []
        for key, d in WS["per_cell_window"].items():
            cell, wk = key.split("|")
            val = d.get("val", [None])[0]
            test = d.get("test", [None])[0]
            vsd = d.get("val", [None, None])[1] if len(d.get("val", [])) > 1 else ""
            tsd = d.get("test", [None, None])[1] if len(d.get("test", [])) > 1 else ""
            rows.append([CELL_LABEL.get(cell, cell), int(wk), val, vsd, test, tsd])
        rows.sort(key=lambda r: (r[0], r[1]))
        written["window_sweep.csv"] = _w("window_sweep.csv", rows,
                                         ["cell", "half_kb", "val_pearson", "val_std", "test_pearson", "test_std"])

    # deep baselines (Transformer/Hybrid real; lstm/gru/tcn/mlp pending)
    rows = []
    for c in CELLS:
        vals = []
        for s in SEEDS:
            sm = RES / f"FINAL_{c}_seed{s}" / "summary.json"
            if sm.exists():
                vals.append(json.loads(sm.read_text())["test"]["per_cell_pearson"][c])
        rows.append([CELL_LABEL[c], "CNN (reference)", sum(vals) / len(vals) if vals else "", len(vals), "done"])
        for arch, lab in (("transformer", "Transformer"), ("hybrid", "Hybrid")):
            v = []
            for s in SEEDS:
                sm = RES / f"ARCH_{arch}_{c}_seed{s}" / "summary.json"
                if sm.exists():
                    v.append(json.loads(sm.read_text())["test"]["per_cell_pearson"][c])
            rows.append([CELL_LABEL[c], lab, sum(v) / len(v) if v else "", len(v), "done" if v else "pending"])
        for lab in ("Bi-LSTM", "Bi-GRU", "TCN", "MLP"):
            rows.append([CELL_LABEL[c], lab, "", 0, "pending"])
    written["deep_baselines.csv"] = _w("deep_baselines.csv", rows, ["cell", "model", "pearson", "n_seeds", "status"])

    SS = load("revision/split_selection.json")
    if SS and SS.get("status") == "ok":
        wc = SS["worst_cell_distribution"]
        _w("split_summary.csv",
           [["chosen_chr10_16_20", SS["chosen_chr10_16_20"]["worst_cell"], SS["chosen_worst_cell_quantile"]],
            ["old_chr11_16_22", SS["old_chr11_16_22"]["worst_cell"], SS["old_worst_cell_quantile"]],
            ["combos_median", wc["median"], 0.5], ["combos_max", wc["max"], 1.0], ["combos_min", wc["min"], 0.0]],
           ["combo", "worst_cell", "quantile"])
        written["split_summary.csv"] = 5

    print("tidy CSVs written to", TIDY)
    for k, v in written.items():
        print(f"  {k}: {v} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
