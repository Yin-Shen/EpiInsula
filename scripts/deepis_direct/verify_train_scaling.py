#!/usr/bin/env python3
"""Verify split-aware Direct scaling against float32 HDF5 and float16 caches.

The scientific repair fits a second RobustScaler in the coordinate stored in
the HDF5.  This script validates the real four-cell artifacts and writes a
durable report.  It never changes an HDF5/cache/checkpoint.
"""
from __future__ import annotations

import os

import ast
import json
import struct
import zipfile
from pathlib import Path

import h5py
import numpy as np

from src.deepis_direct.data import (
    DataConfig,
    EPI_CHANNELS,
    EPI_NAMES,
    fit_input_standardizer,
    h5_path,
    cache_path,
)


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
CELLS = ("h1hesc", "gm12878", "imr90", "k562")
VAL_CHROMS = (7,)
TEST_CHROMS = (9, 15, 19)
N_EVAL_ROWS = 512
MIN_PEARSON = 0.99999
MAX_Q999_ABS_ERROR = 0.01
OUT = ROOT / "reports/manuscript_restructure_20260710/train_scaling_verification.json"


def mmap_stored_npz_member(path: Path, member: str = "x6.npy") -> np.memmap:
    """Memory-map an uncompressed NPY member written by numpy.savez."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(member)
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{path}:{member} is compressed and cannot be memmapped")
        header_offset = info.header_offset
    with path.open("rb") as handle:
        handle.seek(header_offset)
        local = handle.read(30)
        fields = struct.unpack("<IHHHHHIIIHH", local)
        signature, compression = fields[0], fields[3]
        name_len, extra_len = fields[-2], fields[-1]
        if signature != 0x04034B50 or compression != 0:
            raise ValueError(f"invalid uncompressed ZIP member in {path}")
        handle.seek(header_offset + 30 + name_len + extra_len)
        if handle.read(6) != b"\x93NUMPY":
            raise ValueError(f"missing NPY header in {path}:{member}")
        major, _minor = handle.read(2)
        length_bytes = 2 if major == 1 else 4
        fmt = "<H" if major == 1 else "<I"
        header_len = struct.unpack(fmt, handle.read(length_bytes))[0]
        metadata = ast.literal_eval(handle.read(header_len).decode("latin1").strip())
        data_offset = handle.tell()
    order = "F" if metadata["fortran_order"] else "C"
    return np.memmap(
        path,
        mode="r",
        dtype=np.dtype(metadata["descr"]),
        offset=data_offset,
        shape=metadata["shape"],
        order=order,
    )


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64, copy=False).reshape(-1)
    b = b.astype(np.float64, copy=False).reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def verify_cell(cell: str) -> dict:
    config = DataConfig(
        cells=(cell,),
        variant="win1m",
        val_chroms=VAL_CHROMS,
        test_chroms=TEST_CHROMS,
        input_scaling="train_robust",
    )
    standardizer = fit_input_standardizer(config)
    if standardizer is None:
        raise RuntimeError("train_robust unexpectedly returned no standardizer")
    h5_file = h5_path(cell, "win1m")
    cache_file = cache_path(cell, "win1m", EPI_CHANNELS)
    cache_x = mmap_stored_npz_member(cache_file)
    with h5py.File(h5_file, "r") as h5:
        chrom = h5["chrom_id"][:].astype(np.int16)
        valid = h5["valid_mask"][:].astype(bool)
        eligible = np.flatnonzero(valid & (chrom < 22))
        chosen = eligible[
            np.linspace(0, len(eligible) - 1, num=min(N_EVAL_ROWS, len(eligible)), dtype=np.int64)
        ]
        h5_values = np.asarray(h5["X_coarse"][chosen, :6, :], dtype=np.float32)
    cache_values = np.asarray(cache_x[chosen], dtype=np.float32)

    h5_clean = standardizer.transform(cell, h5_values.copy(), EPI_CHANNELS)
    cache_clean = standardizer.transform(cell, cache_values.copy(), EPI_CHANNELS)
    np.arcsinh(h5_clean, out=h5_clean)
    np.arcsinh(cache_clean, out=cache_clean)

    channel_report = {}
    for channel_id, name in enumerate(EPI_NAMES):
        difference = np.abs(cache_clean[:, channel_id] - h5_clean[:, channel_id])
        corr = pearson(cache_clean[:, channel_id], h5_clean[:, channel_id])
        q999 = float(np.quantile(difference, 0.999))
        passed = bool(corr > MIN_PEARSON and q999 < MAX_Q999_ABS_ERROR)
        channel_report[name] = {
            "pearson_cache_vs_h5": corr,
            "abs_error_median": float(np.median(difference)),
            "abs_error_q99": float(np.quantile(difference, 0.99)),
            "abs_error_q999": q999,
            "abs_error_max": float(difference.max()),
            "pass": passed,
        }

    provenance = standardizer.provenance[cell]
    train = set(provenance["train_chrom_ids"])
    val = set(provenance["val_chrom_ids"])
    test = set(provenance["test_chrom_ids"])
    split_disjoint = not (train & val or train & test or val & test)
    expected_train = set(range(22)) - set(VAL_CHROMS) - set(TEST_CHROMS)
    train_exact = train == expected_train
    return {
        "cell": cell,
        "n_eval_rows": int(len(chosen)),
        "input_standardizer": standardizer.as_dict(),
        "split_disjoint": split_disjoint,
        "train_chromosomes_exact": train_exact,
        "channels": channel_report,
        "pass": bool(
            split_disjoint
            and train_exact
            and all(item["pass"] for item in channel_report.values())
        ),
    }


def main() -> int:
    cells = {}
    for cell in CELLS:
        report = verify_cell(cell)
        cells[cell] = report
        worst_q999 = max(item["abs_error_q999"] for item in report["channels"].values())
        min_corr = min(item["pearson_cache_vs_h5"] for item in report["channels"].values())
        print(
            f"{cell:9s} pass={report['pass']} min_r={min_corr:.8f} "
            f"worst_q999={worst_q999:.6g}",
            flush=True,
        )
    output = {
        "design": "train-only second RobustScaler before arcsinh; selected chr8 val and chr10/16/20 test",
        "acceptance": {
            "min_pearson_cache_vs_float32_h5": MIN_PEARSON,
            "max_q999_abs_error_after_arcsinh": MAX_Q999_ABS_ERROR,
        },
        "cells": cells,
        "all_pass": all(report["pass"] for report in cells.values()),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"all_pass={output['all_pass']} report={OUT}", flush=True)
    return 0 if output["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

