from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import joblib
import numpy as np
import pyBigWig
from pyfaidx import Fasta
from sklearn.preprocessing import RobustScaler

from epiinsula.bigwig import CellLineSpec, load_cell_specs, open_bigwig
from epiinsula.config import chromosome_order, input_channel_count, input_channel_names, load_config, project_root, resolve_path, resolve_reference_fasta, sequence_feature_names
from epiinsula.progress import log_progress
from epiinsula.provenance import portable_path


@dataclass(frozen=True)
class BuildResult:
    h5_path: Path
    stats_path: Path
    n_samples: int


def split_for(cell_line: str, chrom: str, cfg: dict[str, Any]) -> str | None:
    loco = set(cfg["splits"]["loco_holdout_cell_lines"])
    if cell_line in loco:
        return "test_loco"
    if chrom in set(cfg["splits"]["train_chroms"]):
        return "train"
    if chrom in set(cfg["splits"]["val_chroms"]):
        return "val"
    if chrom in set(cfg["splits"]["test_chroms"]):
        return "test_id"
    return None


def make_maps(cfg: dict[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
    cell_map = {name: i for i, name in enumerate(cfg["cell_lines"].keys())}
    chrom_map = {name: i for i, name in enumerate(chromosome_order(cfg["genome"]["chromosomes"]))}
    return cell_map, chrom_map


def append_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def read_signal(path: Path, chrom: str, chrom_size: int, transform: str = "none") -> tuple[np.ndarray, np.ndarray]:
    bw = open_bigwig(path)
    try:
        chroms = bw.chroms()
        if chrom not in chroms:
            return np.zeros(chrom_size, dtype=np.float32), np.zeros(chrom_size, dtype=bool)
        available = min(chrom_size, int(chroms[chrom]))
        values = bw.values(chrom, 0, available, numpy=True)
    finally:
        bw.close()
    arr = np.zeros(chrom_size, dtype=np.float32)
    finite = np.zeros(chrom_size, dtype=bool)
    if available > 0:
        read_arr = np.asarray(values, dtype=np.float32)
        read_finite = np.isfinite(read_arr)
        arr[:available] = np.nan_to_num(read_arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        finite[:available] = read_finite
    clean = arr
    if transform == "log1p":
        clean = np.log1p(np.maximum(clean, 0.0)).astype(np.float32)
    elif transform != "none":
        raise ValueError(f"unknown signal transform: {transform}")
    return clean, finite


def interval_means(prefix: np.ndarray, starts: np.ndarray, step: int, n_bins: int) -> np.ndarray:
    out = np.empty((starts.size, n_bins), dtype=np.float32)
    for j in range(n_bins):
        s = starts + j * step
        e = s + step
        out[:, j] = (prefix[e] - prefix[s]) / float(step)
    return out


def sequence_feature_vector(seq: np.ndarray, feature: str) -> np.ndarray:
    if feature == "SEQ_A":
        return (seq == ord("A")).astype(np.float32)
    if feature == "SEQ_C":
        return (seq == ord("C")).astype(np.float32)
    if feature == "SEQ_G":
        return (seq == ord("G")).astype(np.float32)
    if feature == "SEQ_T":
        return (seq == ord("T")).astype(np.float32)
    if feature == "SEQ_GC":
        return ((seq == ord("G")) | (seq == ord("C"))).astype(np.float32)
    if feature == "SEQ_CPG":
        out = np.zeros(seq.shape[0], dtype=np.float32)
        if seq.shape[0] > 1:
            out[:-1] = ((seq[:-1] == ord("C")) & (seq[1:] == ord("G"))).astype(np.float32)
        return out
    if feature == "SEQ_N":
        return (seq == ord("N")).astype(np.float32)
    raise ValueError(f"unknown sequence feature: {feature}")


def add_sequence_features(
    fine: np.ndarray,
    coarse: np.ndarray,
    chrom_seq: str,
    starts_fine: np.ndarray,
    starts_coarse: np.ndarray,
    fine_step: int,
    coarse_step: int,
    fine_len: int,
    coarse_len: int,
    start_channel: int,
    features: list[str],
) -> None:
    if not features:
        return
    seq = np.frombuffer(chrom_seq.upper().encode("ascii"), dtype=np.uint8)
    for offset, feature in enumerate(features):
        values = sequence_feature_vector(seq, feature)
        prefix = np.concatenate(([0.0], values.astype(np.float64).cumsum()))
        channel = start_channel + offset
        fine[:, channel, :] = interval_means(prefix, starts_fine, fine_step, fine_len)
        coarse[:, channel, :] = interval_means(prefix, starts_coarse, coarse_step, coarse_len)


def collect_scaler_samples(specs: list[CellLineSpec], cfg: dict[str, Any]) -> dict[str, RobustScaler]:
    signal_order = cfg["signals"]["active"]
    train_chroms = set(cfg["splits"]["train_chroms"])
    loco = set(cfg["splits"]["loco_holdout_cell_lines"])
    stride = int(cfg["preprocessing"]["scaler_sample_stride_bp"])
    cap = int(cfg["preprocessing"]["scaler_max_values_per_signal"])
    buckets: dict[str, list[np.ndarray]] = {signal: [] for signal in signal_order}
    counts = defaultdict(int)
    for spec in specs:
        if spec.name in loco:
            continue
        for signal in signal_order:
            for chrom in cfg["genome"]["chromosomes"]:
                if chrom not in train_chroms:
                    continue
                if counts[signal] >= cap:
                    break
                bw = open_bigwig(spec.signals[signal])
                try:
                    chroms = bw.chroms()
                    if chrom not in chroms:
                        continue
                    values = bw.values(chrom, 0, int(chroms[chrom]), numpy=True)
                finally:
                    bw.close()
                arr = np.asarray(values, dtype=np.float32)[::stride]
                arr = arr[np.isfinite(arr)]
                transform = cfg["preprocessing"].get("signal_transform", "none")
                if transform == "log1p":
                    arr = np.log1p(np.maximum(arr, 0.0)).astype(np.float32)
                elif transform != "none":
                    raise ValueError(f"unknown signal transform: {transform}")
                if arr.size == 0:
                    continue
                need = cap - counts[signal]
                if arr.size > need:
                    arr = arr[:need]
                buckets[signal].append(arr.astype(np.float32))
                counts[signal] += int(arr.size)
    scalers = {}
    for signal, parts in buckets.items():
        if not parts:
            raise RuntimeError(f"no scaler samples collected for {signal}")
        merged = np.concatenate(parts).reshape(-1, 1)
        scaler = RobustScaler()
        scaler.fit(merged)
        scalers[signal] = scaler
    return scalers


def save_scalers(scalers: dict[str, RobustScaler], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for signal, scaler in scalers.items():
        safe = signal.replace("-seq", "").replace("/", "_")
        joblib.dump(scaler, out_dir / f"scaler_{safe}.pkl")


def create_datasets(h5: h5py.File, cfg: dict[str, Any], n_signals: int) -> dict[str, h5py.Dataset]:
    fine_len = (2 * cfg["windows"]["fine_half_window"]) // cfg["windows"]["fine_step"]
    coarse_len = (2 * cfg["windows"]["coarse_half_window"]) // cfg["windows"]["coarse_step"]
    chunk = int(cfg["preprocessing"]["h5_chunk_samples"])
    compression = cfg["preprocessing"]["compression"]
    datasets = {
        "X_fine": h5.create_dataset(
            "X_fine",
            shape=(0, n_signals, fine_len),
            maxshape=(None, n_signals, fine_len),
            chunks=(chunk, n_signals, fine_len),
            dtype="float32",
            compression=compression,
        ),
        "X_coarse": h5.create_dataset(
            "X_coarse",
            shape=(0, n_signals, coarse_len),
            maxshape=(None, n_signals, coarse_len),
            chunks=(chunk, n_signals, coarse_len),
            dtype="float32",
            compression=compression,
        ),
        "y": h5.create_dataset("y", shape=(0,), maxshape=(None,), chunks=(chunk,), dtype="float32", compression=compression),
        "cell_line_id": h5.create_dataset("cell_line_id", shape=(0,), maxshape=(None,), chunks=(chunk,), dtype="int8", compression=compression),
        "chrom_id": h5.create_dataset("chrom_id", shape=(0,), maxshape=(None,), chunks=(chunk,), dtype="int8", compression=compression),
        "sample_pos": h5.create_dataset("sample_pos", shape=(0,), maxshape=(None,), chunks=(chunk,), dtype="int64", compression=compression),
        "valid_mask": h5.create_dataset("valid_mask", shape=(0,), maxshape=(None,), chunks=(chunk,), dtype="bool", compression=compression),
        "split_id": h5.create_dataset("split_id", shape=(0,), maxshape=(None,), chunks=(chunk,), dtype="int8", compression=compression),
    }
    return datasets


def append_block(datasets: dict[str, h5py.Dataset], block: dict[str, np.ndarray]) -> None:
    n_old = int(datasets["y"].shape[0])
    n_new = int(block["y"].shape[0])
    if n_new == 0:
        return
    end = n_old + n_new
    for key, ds in datasets.items():
        ds.resize((end,) + ds.shape[1:])
        ds[n_old:end] = block[key]


def target_means(target: np.ndarray, n_bins: int, bin_size: int) -> tuple[np.ndarray, np.ndarray]:
    usable = n_bins * bin_size
    arr = target[:usable].reshape(n_bins, bin_size)
    finite = np.isfinite(arr)
    counts = finite.sum(axis=1)
    sums = np.where(finite, arr, 0.0).sum(axis=1)
    y = np.zeros(n_bins, dtype=np.float32)
    mask = counts > 0
    y[mask] = (sums[mask] / counts[mask]).astype(np.float32)
    frac = (counts / float(bin_size)).astype(np.float32)
    return y, frac


def build_chrom_block(
    spec: CellLineSpec,
    chrom: str,
    split: str,
    cfg: dict[str, Any],
    cell_map: dict[str, int],
    chrom_map: dict[str, int],
    scalers: dict[str, RobustScaler],
    fasta: Fasta | None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    windows = cfg["windows"]
    signal_order = cfg["signals"]["active"]
    seq_features = sequence_feature_names(cfg)
    split_ids = cfg["split_ids"]
    bin_size = int(windows["bin_size"])
    fine_half = int(windows["fine_half_window"])
    fine_step = int(windows["fine_step"])
    coarse_half = int(windows["coarse_half_window"])
    coarse_step = int(windows["coarse_step"])
    target_bw = pyBigWig.open(str(spec.target))
    if target_bw is None:
        raise OSError(f"failed to open target bigWig: {spec.target}")
    try:
        chrom_sizes = target_bw.chroms()
        if chrom not in chrom_sizes:
            return empty_block(cfg), {"n_total_bins": 0, "n_valid": 0, "valid_rate": 0.0}
        chrom_size = int(chrom_sizes[chrom])
        target_raw = np.asarray(target_bw.values(chrom, 0, chrom_size, numpy=True), dtype=np.float32)
    finally:
        target_bw.close()
    n_bins = chrom_size // bin_size
    centers = (np.arange(n_bins, dtype=np.int64) * bin_size) + (bin_size // 2)
    sample_pos_all = np.arange(n_bins, dtype=np.int64) * bin_size
    y_all, target_frac = target_means(target_raw, n_bins, bin_size)
    min_target_frac = float(cfg["sanity"]["min_target_finite_fraction"])
    valid = target_frac >= min_target_frac
    valid &= centers - coarse_half >= 0
    valid &= centers + coarse_half <= chrom_size
    valid_idx = np.where(valid)[0]
    n_valid = int(valid_idx.size)
    if n_valid == 0:
        return empty_block(cfg), {"n_total_bins": int(n_bins), "n_valid": 0, "valid_rate": 0.0}
    fine_len = (2 * fine_half) // fine_step
    coarse_len = (2 * coarse_half) // coarse_step
    n_channels = input_channel_count(cfg)
    fine = np.empty((n_valid, n_channels, fine_len), dtype=np.float32)
    coarse = np.empty((n_valid, n_channels, coarse_len), dtype=np.float32)
    starts_fine = (centers[valid_idx] - fine_half).astype(np.int64)
    starts_coarse = (centers[valid_idx] - coarse_half).astype(np.int64)
    min_signal_frac = float(cfg["preprocessing"]["min_signal_finite_fraction"])
    signal_valid = np.ones(n_valid, dtype=bool)
    for signal_i, signal in enumerate(signal_order):
        raw, finite = read_signal(spec.signals[signal], chrom, chrom_size, cfg["preprocessing"].get("signal_transform", "none"))
        finite_prefix = np.concatenate(([0], finite.astype(np.int32).cumsum()))
        prefix = np.concatenate(([0.0], raw.astype(np.float64).cumsum()))
        fine[:, signal_i, :] = interval_means(prefix, starts_fine, fine_step, fine_len)
        coarse[:, signal_i, :] = interval_means(prefix, starts_coarse, coarse_step, coarse_len)
        fine_count = interval_means(finite_prefix, starts_fine, fine_step, fine_len)
        coarse_count = interval_means(finite_prefix, starts_coarse, coarse_step, coarse_len)
        signal_valid &= fine_count.mean(axis=1) >= min_signal_frac
        signal_valid &= coarse_count.mean(axis=1) >= min_signal_frac
    if seq_features:
        if fasta is None:
            raise RuntimeError("sequence features are enabled but FASTA is unavailable")
        chrom_seq = str(fasta[chrom][0:chrom_size])
        add_sequence_features(
            fine,
            coarse,
            chrom_seq,
            starts_fine,
            starts_coarse,
            fine_step,
            coarse_step,
            fine_len,
            coarse_len,
            len(signal_order),
            seq_features,
        )
    if not signal_valid.all():
        fine = fine[signal_valid]
        coarse = coarse[signal_valid]
        valid_idx = valid_idx[signal_valid]
        n_valid = int(valid_idx.size)
    for signal_i, signal in enumerate(signal_order):
        scaler = scalers[signal]
        fine[:, signal_i, :] = scaler.transform(fine[:, signal_i, :].reshape(-1, 1)).reshape(n_valid, fine_len)
        coarse[:, signal_i, :] = scaler.transform(coarse[:, signal_i, :].reshape(-1, 1)).reshape(n_valid, coarse_len)
    block = {
        "X_fine": fine.astype(np.float32),
        "X_coarse": coarse.astype(np.float32),
        "y": y_all[valid_idx].astype(np.float32),
        "cell_line_id": np.full(n_valid, cell_map[spec.name], dtype=np.int8),
        "chrom_id": np.full(n_valid, chrom_map[chrom], dtype=np.int8),
        "sample_pos": sample_pos_all[valid_idx].astype(np.int64),
        "valid_mask": np.ones(n_valid, dtype=bool),
        "split_id": np.full(n_valid, split_ids[split], dtype=np.int8),
    }
    stats = {
        "n_total_bins": int(n_bins),
        "n_valid": int(n_valid),
        "valid_rate": float(n_valid / max(n_bins, 1)),
        "y_mean": float(np.mean(block["y"])) if n_valid else math.nan,
        "y_std": float(np.std(block["y"])) if n_valid else math.nan,
        "y_q01": float(np.quantile(block["y"], 0.01)) if n_valid else math.nan,
        "y_q50": float(np.quantile(block["y"], 0.50)) if n_valid else math.nan,
        "y_q99": float(np.quantile(block["y"], 0.99)) if n_valid else math.nan,
        "split": split,
    }
    return block, stats


def empty_block(cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    signal_n = input_channel_count(cfg)
    fine_len = (2 * cfg["windows"]["fine_half_window"]) // cfg["windows"]["fine_step"]
    coarse_len = (2 * cfg["windows"]["coarse_half_window"]) // cfg["windows"]["coarse_step"]
    return {
        "X_fine": np.empty((0, signal_n, fine_len), dtype=np.float32),
        "X_coarse": np.empty((0, signal_n, coarse_len), dtype=np.float32),
        "y": np.empty((0,), dtype=np.float32),
        "cell_line_id": np.empty((0,), dtype=np.int8),
        "chrom_id": np.empty((0,), dtype=np.int8),
        "sample_pos": np.empty((0,), dtype=np.int64),
        "valid_mask": np.empty((0,), dtype=bool),
        "split_id": np.empty((0,), dtype=np.int8),
    }


def build_processed(config_path: str | Path | dict[str, Any]) -> BuildResult:
    cfg = load_config(config_path) if not isinstance(config_path, dict) else config_path
    root = project_root()
    specs = load_cell_specs(cfg)
    cell_map, chrom_map = make_maps(cfg)
    fasta = Fasta(str(resolve_reference_fasta(cfg)), as_raw=True, sequence_always_upper=True) if sequence_feature_names(cfg) else None
    append_json(resolve_path(cfg["paths"]["cell_line_map"], root), cell_map)
    append_json(resolve_path(cfg["paths"]["chrom_map"], root), chrom_map)
    log_progress("Step 1 build started")
    scalers = collect_scaler_samples(specs, cfg)
    save_scalers(scalers, resolve_path(cfg["paths"]["processed"], root) / "scalers" / "phase1")
    h5_path = resolve_path(cfg["paths"]["joint_h5"], root)
    stats_path = resolve_path(cfg["paths"]["processed_stats"], root)
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    if h5_path.exists():
        h5_path.unlink()
    by_cell_chrom = []
    by_split = defaultdict(int)
    with h5py.File(h5_path, "w") as h5:
        h5.attrs["config_path"] = portable_path(
            cfg.get("_config_path", "merged_config"), root
        )
        h5.attrs["signal_order"] = json.dumps(cfg["signals"]["active"], ensure_ascii=False)
        h5.attrs["input_channel_order"] = json.dumps(input_channel_names(cfg), ensure_ascii=False)
        h5.attrs["cell_line_map"] = json.dumps(cell_map, ensure_ascii=False)
        h5.attrs["chrom_map"] = json.dumps(chrom_map, ensure_ascii=False)
        h5.attrs["split_ids"] = json.dumps(cfg["split_ids"], ensure_ascii=False)
        datasets = create_datasets(h5, cfg, input_channel_count(cfg))
        try:
            for spec in specs:
                for chrom in chromosome_order(cfg["genome"]["chromosomes"]):
                    split = split_for(spec.name, chrom, cfg)
                    if split is None:
                        continue
                    block, stats = build_chrom_block(spec, chrom, split, cfg, cell_map, chrom_map, scalers, fasta)
                    append_block(datasets, block)
                    stats.update({"cell_line": spec.name, "chrom": chrom})
                    by_cell_chrom.append(stats)
                    by_split[split] += int(stats["n_valid"])
                    print(f"{spec.name} {chrom} {split} n={stats['n_valid']} valid={stats['valid_rate']:.3f}", flush=True)
        finally:
            if fasta is not None:
                fasta.close()
    total = int(sum(by_split.values()))
    payload = {
        "h5_path": h5_path.relative_to(root).as_posix(),
        "n_samples": total,
        "by_split": dict(by_split),
        "by_cell_chrom": by_cell_chrom,
        "cell_line_map": cell_map,
        "chrom_map": chrom_map,
        "split_ids": cfg["split_ids"],
    }
    append_json(stats_path, payload)
    log_progress(
        f"Step 1 build completed n_samples={total} "
        f"h5={h5_path.relative_to(root).as_posix()}"
    )
    return BuildResult(h5_path=h5_path, stats_path=stats_path, n_samples=total)
