#!/usr/bin/env python3
"""Rebuild the four per-cell HDF5 with an arbitrary coarse half-window (a 'variant').

Reuses the audited corrected unified configs; overrides only the coarse window and
the output paths (-> *_<variant>.*). Used to build larger-window substrates for the
window-size sweep (e.g. --half-window-kb 1000 --variant win1m => +/-1Mb).
Larger half-windows drop more loci near chromosome ends (build validity rule).
"""
from __future__ import annotations

import os

import argparse
import sys
from pathlib import Path

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from src.data.build_processed import build_processed  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.merge import deep_merge, load_yaml  # noqa: E402

CELLS = ["h1hesc", "gm12878", "imr90", "k562"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--half-window-kb", type=int, required=True)
    ap.add_argument("--variant", required=True)
    args = ap.parse_args()
    hw = args.half_window_kb * 1000

    base = str(ROOT / "configs/base.yaml")
    for cell in CELLS:
        cfg = load_config(base)
        unified = ROOT / f"configs/v8_singlecell/unified/v8_singlecell_unified_{cell}.yaml"
        cfg = deep_merge(cfg, load_yaml(str(unified)))
        cfg["windows"]["coarse_half_window"] = hw
        p = cfg["paths"]
        p["joint_h5"] = f"data/processed/joint_v8_{cell}_{args.variant}.h5"
        p["processed_stats"] = f"data/processed/joint_v8_{cell}_{args.variant}_stats.json"
        p["cell_line_map"] = f"data/processed/cell_line_map_{cell}_{args.variant}.json"
        p["chrom_map"] = f"data/processed/chrom_map_{cell}_{args.variant}.json"
        p["processed"] = f"data/processed/{cell}_{args.variant}_work"
        cfg["_config_path"] = f"{args.variant} override (coarse_half_window={hw})"
        print(
            f"[build] {cell} {args.variant} coarse_half_window={hw} "
            f"coarse_step={cfg['windows']['coarse_step']} -> {p['joint_h5']}",
            flush=True,
        )
        res = build_processed(cfg)
        print(f"[done] {cell}: {res.h5_path} n_samples={res.n_samples}", flush=True)
    print(f"[ALL-DONE {args.variant}]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
