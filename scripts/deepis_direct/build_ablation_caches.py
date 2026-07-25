"""Pre-build float16 channel-subset caches for the channel-ablation sweep.

Without this, a --drop-channel training run misses the (channel-subset-aware)
cache and falls back to an uncached H5 fancy-index read on the ~19 GB win1m
file, which is slow enough to dominate the wall-clock cost of a 32-run sweep.
Building each subset's cache once (per cell) lets all 3 seeds of that ablation
route reuse it.

Run once before scripts/deepis_direct/run_channel_ablation.sh.
"""
from __future__ import annotations

from src.deepis_direct.data import CELLS, EPI_NAMES, build_cell_cache

VARIANT = "win1m"

# name -> indices to DROP (mirrors the routes run_channel_ablation.sh trains)
ROUTES = {
    "RAD21-out": ["RAD21"],
    "CTCF-out": ["CTCF"],
    "ATAC-out": ["ATAC-seq"],
    "histones-out": ["H3K4me1", "H3K4me3", "H3K27ac"],
}


def main() -> int:
    name_to_idx = {n: i for i, n in enumerate(EPI_NAMES)}
    for route, drop_names in ROUTES.items():
        drop_idx = {name_to_idx[n] for n in drop_names}
        keep = tuple(i for i in range(len(EPI_NAMES)) if i not in drop_idx)
        for cell in CELLS:
            out = build_cell_cache(cell, variant=VARIANT, epi_channels=keep)
            print(f"{route:14s} {cell:9s} keep={keep} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
