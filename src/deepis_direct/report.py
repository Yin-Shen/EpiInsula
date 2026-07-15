"""Aggregate per-cell EpiInsula results into a master table.

Strictly within-cell, per-cell, no transfer. For each cell it summarizes the
3-seed mean +/- std of the deep model (overall + per-chromosome Pearson, MSE,
and boundary-F1) next to the shallow baselines (B1 CTCF-only, B2 Ridge, B3
XGBoost). The deep number is read as a gain over the strongest shallow baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.deepis_direct.boundary import evaluate_boundaries
from src.deepis_direct.evaluate import evaluate_run

ROOT = Path("/home/coder/DeepIS_v8")
RESULTS = ROOT / "results/deepis_direct"
CELLS = ("h1hesc", "gm12878", "imr90", "k562")
SEEDS = (42, 13, 99)
TEST_CHROMS = ("chr11", "chr16", "chr22")


def _ms(values: list[float]) -> tuple[float, float, int]:
    v = [x for x in values if x == x]
    if not v:
        return float("nan"), float("nan"), 0
    return float(np.mean(v)), float(np.std(v)), len(v)


def aggregate(
    tag_prefix: str = "B", with_boundary: bool = True, baselines_dir: str = "baselines"
) -> dict:
    out: dict[str, dict] = {}
    for cell in CELLS:
        overall, mse, bf1 = [], [], []
        per_chrom: dict[str, list[float]] = {c: [] for c in TEST_CHROMS}
        seeds_found = []
        for seed in SEEDS:
            run_dir = RESULTS / f"{tag_prefix}_{cell}_seed{seed}"
            if not (run_dir / "summary.json").exists():
                continue
            seeds_found.append(seed)
            block = evaluate_run(run_dir)["metrics"].get(cell)
            if block:
                overall.append(block["overall"]["pearson"])
                mse.append(block["overall"]["mse"])
                for c in TEST_CHROMS:
                    if c in block["per_chrom"]:
                        per_chrom[c].append(block["per_chrom"][c]["pearson"])
            if with_boundary and (run_dir / "best.pt").exists():
                try:
                    bf1.append(evaluate_boundaries(run_dir)["test"]["tol_10kb"]["f1"])
                except Exception:
                    pass

        baselines = {}
        bl_path = RESULTS / baselines_dir / f"{cell}.json"
        if bl_path.exists():
            bl = json.loads(bl_path.read_text())["baselines"]
            for k in ("B1_ridge_ctcf", "B2_ridge_all", "B3_xgboost"):
                baselines[k] = bl.get(k, {}).get("overall", float("nan"))

        out[cell] = {
            "seeds": seeds_found,
            "model_overall_pearson": _ms(overall),
            "model_mse": _ms(mse),
            "model_boundary_f1_10kb": _ms(bf1),
            "model_per_chrom_pearson": {c: _ms(per_chrom[c]) for c in TEST_CHROMS},
            "baselines": baselines,
        }
    return out


def _fmt_ms(ms: tuple[float, float, int]) -> str:
    m, s, n = ms
    if n == 0:
        return "   n/a   "
    return f"{m:.4f}±{s:.4f}"


def format_table(agg: dict) -> str:
    lines = [
        "EpiInsula — per-cell, within-cell, NO transfer (3-seed mean±std)",
        "=" * 92,
        f"{'cell':9s} {'model Pearson':16s} {'B3 XGB':8s} {'B2 Ridge':9s} "
        f"{'B1 CTCF':8s} {'bnd-F1±10kb':14s} {'MSE':10s}",
        "-" * 92,
    ]
    for cell, r in agg.items():
        b = r["baselines"]
        lines.append(
            f"{cell:9s} {_fmt_ms(r['model_overall_pearson']):16s} "
            f"{b.get('B3_xgboost', float('nan')):.3f}    "
            f"{b.get('B2_ridge_all', float('nan')):.3f}     "
            f"{b.get('B1_ridge_ctcf', float('nan')):.3f}    "
            f"{_fmt_ms(r['model_boundary_f1_10kb']):14s} "
            f"{_fmt_ms(r['model_mse'])}"
        )
    lines.append("-" * 92)
    lines.append("per-chromosome model Pearson (3-seed mean±std):")
    for cell, r in agg.items():
        pcs = "  ".join(
            f"{c}={_fmt_ms(r['model_per_chrom_pearson'][c])}" for c in TEST_CHROMS
        )
        lines.append(f"  {cell:9s} {pcs}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag-prefix", default="B")
    parser.add_argument("--no-boundary", action="store_true")
    parser.add_argument(
        "--baselines-dir",
        default="baselines",
        help="subdir under results/deepis_direct holding {cell}.json baseline "
        "files at the SAME input window as --tag-prefix's runs (e.g. "
        "'baselines_win700' for M700 runs). Defaults to the old +/-250kb "
        "'baselines' dir for backward compatibility with tag-prefix 'B'.",
    )
    args = parser.parse_args()
    agg = aggregate(
        args.tag_prefix, with_boundary=not args.no_boundary, baselines_dir=args.baselines_dir
    )
    # Tag-specific output filename: a fixed "master_summary.json" name would
    # silently overwrite the original +/-250kb ("B" tag) results with numbers
    # from a different window config when re-run with a different --tag-prefix,
    # which is exactly the kind of version-ambiguity that must not happen in a
    # project with multiple window configs on disk at once.
    out_path = RESULTS / f"master_summary_{args.tag_prefix}.json"
    out_path.write_text(json.dumps(agg, indent=2))
    print(format_table(agg))
    print(f"\nwritten: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
