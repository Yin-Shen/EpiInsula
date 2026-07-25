"""Aggregate the input-channel ablation runs (R3) into one table.

Reads results/deepis_direct/ABL_{drop}_{cell}_seed{seed}/summary.json (test
per-cell Pearson) and the full-6-track reference (FINAL_{cell}_seed{seed}), and
reports per-cell delta = ablated - full. CTCF/RAD21 drops have 3 seeds; ATAC and
histones drops currently have seed 42 only (flagged; 3-seed completion is a
pending job in configs/revision, see job_manifest.csv). No retraining here.

Run: PYTHONPATH=. python3 scripts/deepis_direct/aggregate_channel_ablation.py
"""
from __future__ import annotations

import os

import json
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
RES = ROOT / "results/deepis_direct"
OUT = RES / "revision"
OUT.mkdir(parents=True, exist_ok=True)

CELLS = ("h1hesc", "gm12878", "imr90", "k562")
SEEDS = (42, 13, 99)
DROPS = {  # ablation tag -> human label (which of the 6 tracks removed)
    "CTCFout": "drop CTCF",
    "RAD21out": "drop RAD21",
    "ATACout": "drop ATAC-seq",
    "histonesout": "drop H3K4me1+H3K4me3+H3K27ac",
}


def _test_pearson(run: Path, cell: str) -> float | None:
    sm = run / "summary.json"
    if not sm.exists():
        return None
    t = json.loads(sm.read_text())["test"]
    pc = t.get("per_cell_pearson", {})
    return float(pc.get(cell, t.get("macro_pearson"))) if (pc or "macro_pearson" in t) else None


def _seed_values(prefix: str, cell: str) -> list[float]:
    vals = []
    for s in SEEDS:
        v = _test_pearson(RES / f"{prefix}_{cell}_seed{s}", cell)
        if v is not None:
            vals.append(v)
    return vals


def main() -> int:
    out = {"metric": "test per-cell Pearson (chr10/16/20)", "reference": "full 6-track model (FINAL_*)",
           "note": "delta = ablated - full; negative = track carries predictive signal. "
                   "CTCF/RAD21 = 3 seeds; ATAC/histones = seed42 only (3-seed completion pending, job_manifest.csv).",
           "cells": {}}
    for cell in CELLS:
        full = _seed_values("FINAL", cell)
        full_mean = float(np.mean(full)) if full else None
        cell_block = {"full_6track": {"seeds": full, "mean": full_mean, "std": float(np.std(full)) if full else None}}
        for tag, lab in DROPS.items():
            vals = _seed_values(f"ABL_{tag}", cell)
            if not vals:
                cell_block[tag] = {"label": lab, "status": "pending", "seeds": []}
                continue
            mean = float(np.mean(vals))
            cell_block[tag] = {
                "label": lab, "n_seeds": len(vals), "seeds": vals,
                "mean": mean, "std": float(np.std(vals)),
                "delta_vs_full": (mean - full_mean) if full_mean is not None else None,
            }
        out["cells"][cell] = cell_block
    (OUT / "channel_ablation.json").write_text(json.dumps(out, indent=2))

    print("=== channel ablation: delta test-Pearson vs full 6-track (negative = track matters) ===")
    hdr = "cell       full    " + "".join(f"{t:>12}" for t in DROPS)
    print(hdr)
    for cell in CELLS:
        cb = out["cells"][cell]
        row = f"{cell:9s} {cb['full_6track']['mean']:.3f}  "
        for tag in DROPS:
            d = cb[tag].get("delta_vs_full")
            n = cb[tag].get("n_seeds", 0)
            row += f"{(f'{d:+.3f}(s{n})' if d is not None else 'pending'):>12}"
        print(row)
    print(f"[written] {OUT}/channel_ablation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
