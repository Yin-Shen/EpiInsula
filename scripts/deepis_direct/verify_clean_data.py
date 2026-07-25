#!/usr/bin/env python3
"""Deterministic structural verification of the four rebuilt clean HDF5 files.

Checks, per cell and across cells: schema/shape consistency, finiteness on valid
rows, valid-mask rates, split<->chromosome correctness and disjointness (leakage),
duplicate (chrom, pos), insulation-score target distribution, and cross-cell
consistency of channel order / chromosome map / 10 kb grid / sample counts.
Writes a JSON report and prints a summary. Does not touch the GPU.
"""
from __future__ import annotations

import os

import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
CELLS = ("h1hesc", "gm12878", "imr90", "k562")
EXPECTED_CHANNELS = [
    "ATAC-seq", "CTCF", "H3K4me1", "H3K4me3", "H3K27ac", "RAD21",
    "SEQ_A", "SEQ_C", "SEQ_G", "SEQ_T", "SEQ_CPG",
]
EXPECTED = {  # split name -> chromosomes
    "val": {"chr8"},
    "test_id": {"chr11", "chr16", "chr22"},
}
AUDIT_COUNTS = {"h1hesc": 271330, "gm12878": 275008, "imr90": 273692, "k562": 275800}


def h5_path(cell: str) -> Path:
    return ROOT / f"data/processed/joint_v8_{cell}_unified.h5"


def verify_cell(cell: str) -> dict:
    path = h5_path(cell)
    rep: dict = {"cell": cell, "path": str(path), "ok": True, "problems": []}
    with h5py.File(path, "r") as f:
        n = f["y"].shape[0]
        rep["n_samples"] = int(n)
        rep["datasets"] = {k: list(f[k].shape) for k in f.keys()}
        channels = json.loads(f.attrs["input_channel_order"])
        chrom_map = json.loads(f.attrs["chrom_map"])
        split_ids = json.loads(f.attrs["split_ids"])
        rep["channels"] = channels
        rep["config_path"] = str(f.attrs.get("config_path", "<missing>"))
        rep["has_provenance_md5"] = any(
            "md5" in k.lower() or "accession" in k.lower() for k in f.attrs
        )

        if channels != EXPECTED_CHANNELS:
            rep["ok"] = False
            rep["problems"].append(f"channel order mismatch: {channels}")

        # shapes consistent
        for k in ("X_fine", "X_coarse", "split_id", "valid_mask", "chrom_id",
                  "cell_line_id", "sample_pos"):
            if f[k].shape[0] != n:
                rep["ok"] = False
                rep["problems"].append(f"{k} length {f[k].shape[0]} != y {n}")
        rep["X_coarse_shape"] = list(f["X_coarse"].shape)
        rep["X_fine_shape"] = list(f["X_fine"].shape)

        y = f["y"][:].astype(np.float64)
        valid = f["valid_mask"][:].astype(bool)
        split_id = f["split_id"][:]
        chrom_id = f["chrom_id"][:]
        pos = f["sample_pos"][:].astype(np.int64)
        cell_id = f["cell_line_id"][:]

        # finiteness on valid rows: y + sampled X
        if not np.isfinite(y[valid]).all():
            rep["ok"] = False
            rep["problems"].append("non-finite y on valid rows")
        rng = np.random.default_rng(0)
        vidx = np.nonzero(valid)[0]
        sidx = np.sort(rng.choice(vidx, size=min(4000, vidx.size), replace=False))
        xc = f["X_coarse"][sidx]
        xf = f["X_fine"][sidx]
        if not (np.isfinite(xc).all() and np.isfinite(xf).all()):
            rep["ok"] = False
            rep["problems"].append("non-finite X on sampled valid rows")

        rep["valid_rate"] = float(valid.mean())
        rep["cell_line_id_unique"] = [int(x) for x in np.unique(cell_id)]
        rep["y_stats"] = {
            "min": float(y[valid].min()), "median": float(np.median(y[valid])),
            "max": float(y[valid].max()), "mean": float(y[valid].mean()),
            "std": float(y[valid].std()),
        }

        # split <-> chromosome correctness + disjointness (leakage)
        id_to_name = {v: k for k, v in chrom_map.items()}
        split_to_chroms = {}
        for sname, sval in split_ids.items():
            mask = split_id == sval
            chroms = {id_to_name[int(c)] for c in np.unique(chrom_id[mask])} if mask.any() else set()
            split_to_chroms[sname] = sorted(chroms)
        rep["split_to_chroms"] = split_to_chroms
        rep["split_counts"] = {
            sname: int((split_id == sval).sum()) for sname, sval in split_ids.items()
        }
        for sname, expected in EXPECTED.items():
            got = set(split_to_chroms.get(sname, []))
            if got != expected:
                rep["ok"] = False
                rep["problems"].append(f"{sname} chroms {sorted(got)} != {sorted(expected)}")
        # disjointness across train/val/test_id
        tr = set(split_to_chroms.get("train", []))
        va = set(split_to_chroms.get("val", []))
        te = set(split_to_chroms.get("test_id", []))
        if tr & va or tr & te or va & te:
            rep["ok"] = False
            rep["problems"].append("chromosome overlap across splits (LEAKAGE)")

        # duplicate (chrom, pos)
        key = chrom_id.astype(np.int64) * 10**9 + pos
        rep["n_duplicate_locus"] = int(key.size - np.unique(key).size)
        if rep["n_duplicate_locus"] != 0:
            rep["ok"] = False
            rep["problems"].append(f"{rep['n_duplicate_locus']} duplicate (chrom,pos)")

        # 10 kb grid spacing (within a chromosome, consecutive valid positions)
        spacings = []
        for c in np.unique(chrom_id):
            cp = np.sort(pos[chrom_id == c])
            if cp.size > 1:
                spacings.append(np.median(np.diff(cp)))
        rep["median_grid_spacing_bp"] = int(np.median(spacings)) if spacings else -1

        # count vs audit
        rep["audit_count"] = AUDIT_COUNTS.get(cell)
        rep["count_delta_vs_audit"] = (
            int(n - AUDIT_COUNTS[cell]) if cell in AUDIT_COUNTS else None
        )
    return rep


def main() -> int:
    reports = [verify_cell(c) for c in CELLS]

    # cross-cell consistency
    cross = {"ok": True, "problems": []}
    chans = {tuple(r["channels"]) for r in reports}
    if len(chans) != 1:
        cross["ok"] = False
        cross["problems"].append("channel order differs across cells")
    grids = {r["median_grid_spacing_bp"] for r in reports}
    if grids != {10000}:
        cross["ok"] = False
        cross["problems"].append(f"grid spacing not uniformly 10kb: {grids}")
    splits = {json.dumps(r["split_to_chroms"], sort_keys=True) for r in reports}
    if len(splits) != 1:
        cross["ok"] = False
        cross["problems"].append("split->chrom assignment differs across cells")

    out = {"cells": reports, "cross_cell": cross,
           "all_ok": all(r["ok"] for r in reports) and cross["ok"]}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/verify_clean_data_20260626.json").write_text(json.dumps(out, indent=2))

    for r in reports:
        flag = "OK " if r["ok"] else "FAIL"
        yst = r["y_stats"]
        print(f"[{flag}] {r['cell']:8s} n={r['n_samples']} (Δaudit={r['count_delta_vs_audit']:+d}) "
              f"valid={r['valid_rate']:.3f} grid={r['median_grid_spacing_bp']}bp "
              f"dup={r['n_duplicate_locus']} y[min/med/max]={yst['min']:.2f}/{yst['median']:.2f}/{yst['max']:.2f}")
        print(f"        splits: {r['split_to_chroms']['val']=} {r['split_to_chroms']['test_id']=} "
              f"train_n={r['split_counts'].get('train')} val_n={r['split_counts'].get('val')} test_n={r['split_counts'].get('test_id')}")
        print(f"        config_path={Path(r['config_path']).name if r['config_path']!='<missing>' else '<missing>'} "
              f"provenance_md5_in_attrs={r['has_provenance_md5']}")
        if r["problems"]:
            print(f"        PROBLEMS: {r['problems']}")
    print(f"\ncross-cell: {'OK' if cross['ok'] else 'FAIL'} {cross['problems']}")
    print(f"ALL_OK = {out['all_ok']}")
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
