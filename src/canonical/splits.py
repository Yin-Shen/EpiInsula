"""Frozen splits, cell panel, seeds, and canonical h5 map loading."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/home/coder/DeepIS_v8")
CANONICAL_H5 = ROOT / "data/processed/joint_v8_4cell_unified.h5"

# Frozen 4-cell panel and ordering (matches h5 cell_line_map values 0..3).
CELLS = ("H1-hESC", "GM12878", "IMR-90", "K562")
SEEDS = (42, 43, 44)

VAL_CHROMS = ("chr8",)
TEST_CHROMS = ("chr11", "chr16", "chr22")
_NONTRAIN = set(VAL_CHROMS) | set(TEST_CHROMS)


def load_maps(h5_path: str | Path = CANONICAL_H5) -> tuple[dict, dict, dict, list]:
    """Return (cell_line_map, chrom_map, split_ids, input_channel_order) from h5 attrs."""
    import h5py

    with h5py.File(str(h5_path), "r") as f:
        cell_map = json.loads(f.attrs["cell_line_map"])
        chrom_map = json.loads(f.attrs["chrom_map"])
        split_ids = json.loads(f.attrs["split_ids"])
        channel_order = json.loads(f.attrs["input_channel_order"])
    return cell_map, chrom_map, split_ids, channel_order


def chrom_split(chrom_map: dict) -> dict[str, list[int]]:
    """Return {'train','val','test'} chromosome-id lists from a name->id chrom_map."""
    val = sorted(int(chrom_map[c]) for c in VAL_CHROMS)
    test = sorted(int(chrom_map[c]) for c in TEST_CHROMS)
    train = sorted(int(i) for n, i in chrom_map.items() if n not in _NONTRAIN)
    return {"train": train, "val": val, "test": test}


def source_cells(target: str) -> tuple[str, ...]:
    """The 3 source cells for a LOCO target (target excluded)."""
    if target not in CELLS:
        raise ValueError(f"unknown target cell {target!r}; allowed {CELLS}")
    return tuple(c for c in CELLS if c != target)
