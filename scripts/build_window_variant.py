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
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

from epiinsula.build_dataset import build_processed  # noqa: E402
from epiinsula.config import load_config  # noqa: E402
from epiinsula.merge import deep_merge, load_yaml  # noqa: E402

CELLS = ["h1hesc", "gm12878", "imr90", "k562"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--half-window-kb", type=int, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cells", nargs="+", choices=CELLS, default=CELLS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.half_window_kb <= 0:
        raise SystemExit("--half-window-kb must be positive")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.variant) is None:
        raise SystemExit("--variant must contain only letters, numbers, dot, underscore or hyphen")
    hw = args.half_window_kb * 1000

    base = str(ROOT / "configs/base.yaml")
    for cell in args.cells:
        cfg = load_config(base)
        phase_config = ROOT / f"configs/inputs_{cell}.yaml"
        if not phase_config.is_file():
            raise SystemExit(f"missing per-cell config: {phase_config}")
        cfg = deep_merge(cfg, load_yaml(str(phase_config)))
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
        if args.dry_run:
            continue
        res = build_processed(cfg)
        print(
            f"[done] {cell}: {res.h5_path.relative_to(ROOT).as_posix()} "
            f"n_samples={res.n_samples}",
            flush=True,
        )
    status = "DRY-RUN" if args.dry_run else "ALL-DONE"
    print(f"[{status} {args.variant}]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
