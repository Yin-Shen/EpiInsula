#!/usr/bin/env python3
"""Extract the committed GM12878 chr1 example from the rebuilt win1m HDF5."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TRACKS = ("ATAC-seq", "CTCF", "H3K4me1", "H3K4me3", "H3K27ac", "RAD21")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--h5",
        type=Path,
        default=ROOT / "data/processed/joint_v8_gm12878_win1m.h5",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "example_data/gm12878_chr1_example.npz",
    )
    parser.add_argument("--start", type=int, default=110_940_000)
    parser.add_argument("--n-windows", type=int, default=128)
    parser.add_argument("--window-bins", type=int, default=1400)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.n_windows <= 0 or args.window_bins <= 0:
        raise SystemExit("--n-windows and --window-bins must be positive")
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing output: {args.output}")

    expected_pos = args.start + np.arange(args.n_windows, dtype=np.int64) * 10_000
    with h5py.File(args.h5, "r") as h5:
        chrom_map = json.loads(h5.attrs["chrom_map"])
        channel_order = json.loads(h5.attrs["input_channel_order"])
        if channel_order[: len(TRACKS)] != list(TRACKS):
            raise ValueError(f"unexpected first six channels: {channel_order}")
        if h5["X_coarse"].shape[1] < len(TRACKS):
            raise ValueError("HDF5 has fewer than six input channels")
        full_bins = int(h5["X_coarse"].shape[2])
        if args.window_bins > full_bins or (full_bins - args.window_bins) % 2:
            raise ValueError(
                f"cannot center-crop {full_bins} bins to {args.window_bins} bins"
            )
        chrom_id = int(chrom_map["chr1"])
        chrom = h5["chrom_id"][:].astype(np.int16)
        positions = h5["sample_pos"][:].astype(np.int64)
        index_by_pos = {
            int(position): int(index)
            for index, position in zip(
                np.nonzero(chrom == chrom_id)[0], positions[chrom == chrom_id]
            )
        }
        missing = [int(position) for position in expected_pos if int(position) not in index_by_pos]
        if missing:
            raise ValueError(f"missing {len(missing)} requested chr1 positions")
        rows = np.asarray([index_by_pos[int(position)] for position in expected_pos])
        crop_start = (full_bins - args.window_bins) // 2
        crop_stop = crop_start + args.window_bins
        X = h5["X_coarse"][rows, : len(TRACKS), crop_start:crop_stop].astype(
            np.float32
        )
        y = h5["y"][rows].astype(np.float32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X=X,
        y=y,
        pos=expected_pos,
        tracks=np.asarray(TRACKS),
        cell=np.asarray("GM12878"),
        chrom=np.asarray("chr1"),
    )
    print(f"wrote {args.output} sha256={sha256(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
