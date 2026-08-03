"""Pooled multi-cell data loading for EpiInsula.

Reads the per-cell HDF5 files produced by ``scripts/build_dataset.py`` or
``scripts/build_window_variant.py`` and exposes a leakage-controlled dataset for
direct insulation-score
regression. It deliberately uses none of the prior consensus/M0/deviation/LOCO
machinery: each sample is simply (six epigenomic tracks in a local window) ->
(insulation score at the window center).

HDF5 schema (per cell):
  X_coarse  (n, C, L) float32      # L=500 (`unified`) or 2000 (`win1m`) at 1 kb
  X_fine    (n, C, 100) float32    # 100 x 200 bp bins = +/-10 kb
  y         (n,)         float32   # log2 insulation score at the 10 kb center bin
  split_id  (n,)         int8      # 0 train, 1 val, 2 test_id
  valid_mask(n,)         bool
  chrom_id  (n,)         int8
  sample_pos(n,)         int64
  C=6 in the public data-build configuration: ATAC-seq, CTCF, H3K4me1,
  H3K4me3, H3K27ac and RAD21. Legacy local HDF5 files may contain five extra
  sequence-derived channels; the training loader always selects channels 0..5.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.preprocessing import RobustScaler
from torch.utils.data import Dataset

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))
H5_TEMPLATE = "data/processed/joint_v8_{cell}_{variant}.h5"

CELLS: tuple[str, ...] = ("h1hesc", "gm12878", "imr90", "k562")
EPI_CHANNELS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)  # ATAC, CTCF, H3K4me1/3, H3K27ac, RAD21
EPI_NAMES: tuple[str, ...] = ("ATAC-seq", "CTCF", "H3K4me1", "H3K4me3", "H3K27ac", "RAD21")
SPLIT_ID = {"train": 0, "val": 1, "test": 2}
INPUT_SCALER_METHOD = "h5_train_coarse_even_by_chrom_v1"


def input_scaling_from_record(data_config_record: dict) -> str:
    """Resolve checkpoint-era input scaling without rewriting history.

    Runs created before split-aware input scaling did not record this field and
    necessarily used the build-time HDF5 transform.  Treating a missing field as
    the new safe default would make an old checkpoint appear clean and would
    break checkpoint-to-prediction reproduction.
    """
    return str(data_config_record.get("input_scaling", "legacy_h5"))


def input_source_from_record(data_config_record: dict) -> str:
    """Historical Direct runs used float16 caches unless explicitly recorded."""
    return str(data_config_record.get("input_source", "cache_float16"))


@dataclass(frozen=True)
class DataConfig:
    """Immutable configuration for dataset construction."""

    cells: tuple[str, ...] = CELLS
    input_clip: float = 30.0          # generous clip applied AFTER arcsinh (rarely binds)
    use_arcsinh: bool = True
    epi_channels: tuple[int, ...] = EPI_CHANNELS
    variant: str = "unified"          # rebuilt H5 variant, e.g. unified (+/-250 kb) or win1m (+/-1 Mb)
    # `train_robust` is the scientifically safe default.  The HDF5 values are
    # already in an older RobustScaler coordinate, so we fit a second affine
    # RobustScaler on runtime TRAIN chromosomes only.  The affine composition
    # exactly cancels the old scaler (up to cache float16 precision).  The
    # explicit `legacy_h5` mode exists only to reproduce historical checkpoints.
    input_scaling: str = "train_robust"
    # Formal clean runs read float32 HDF5 values so the old affine scaler can be
    # cancelled before any lossy quantization. Historical checkpoints used the
    # float16 cache and must reconstruct with `cache_float16`.
    input_source: str = "h5_float32"
    input_scaler_max_values_per_channel: int = 2_000_000
    # Optional custom chromosome split (chrom_id ints; chr1..22 = 0..21, chrX = 22).
    # When BOTH are set, train/val/test are derived from chrom_id (autosomes only,
    # chrX excluded) instead of the stored split_id. Used for chromosome CV / split search.
    val_chroms: tuple[int, ...] | None = None
    test_chroms: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.cells:
            raise ValueError("at least one cell is required")
        if self.input_clip <= 0:
            raise ValueError("input_clip must be positive")
        if self.input_scaling not in {"train_robust", "legacy_h5"}:
            raise ValueError(
                "input_scaling must be 'train_robust' or 'legacy_h5', got "
                f"{self.input_scaling!r}"
            )
        if self.input_source not in {"h5_float32", "cache_float16"}:
            raise ValueError(
                "input_source must be 'h5_float32' or 'cache_float16', got "
                f"{self.input_source!r}"
            )
        if self.input_scaler_max_values_per_channel <= 0:
            raise ValueError("input_scaler_max_values_per_channel must be positive")
        if len(set(self.epi_channels)) != len(self.epi_channels):
            raise ValueError("epi_channels must be unique")
        if not set(self.epi_channels).issubset(EPI_CHANNELS):
            raise ValueError(f"epi_channels must be a subset of {EPI_CHANNELS}")
        if (self.val_chroms is None) != (self.test_chroms is None):
            raise ValueError("val_chroms and test_chroms must be set together")
        if self.val_chroms is not None:
            if set(self.val_chroms) & set(self.test_chroms):
                raise ValueError("val_chroms and test_chroms must be disjoint")


def _custom_target_chroms(want: int, config: "DataConfig") -> set[int] | None:
    """Chrom_ids for split `want` (0 train / 1 val / 2 test) under custom mode, else None.

    Train = autosomes (0..21) minus the custom val and test chromosomes; chrX (22) is
    never used in custom mode.
    """
    if config.val_chroms is None or config.test_chroms is None:
        return None
    val, test = set(config.val_chroms), set(config.test_chroms)
    if want == 1:
        return val
    if want == 2:
        return test
    return set(range(22)) - val - test  # train


@dataclass(frozen=True)
class YStandardizer:
    """Per-cell affine standardizer for the insulation-score target."""

    mean: dict[str, float]
    std: dict[str, float]

    def encode(self, cell: str, y: np.ndarray) -> np.ndarray:
        return (y - self.mean[cell]) / self.std[cell]

    def decode(self, cell: str, y_std: np.ndarray) -> np.ndarray:
        return y_std * self.std[cell] + self.mean[cell]


@dataclass(frozen=True)
class InputStandardizer:
    """Per-cell, per-original-channel train-only affine input transform.

    Centers/scales live in the coordinate already stored in the HDF5/cache.
    Fitting another RobustScaler in that coordinate algebraically cancels the
    older build-time scaler and is equivalent to a RobustScaler fit directly on
    the selected training chromosomes.  Channel ids are the original 0..5 ids,
    so channel-ablation subsets cannot silently permute parameters.
    """

    center: dict[str, dict[int, float]]
    scale: dict[str, dict[int, float]]
    provenance: dict[str, dict]
    method: str = INPUT_SCALER_METHOD

    def transform(
        self,
        cell: str,
        x: np.ndarray,
        channel_ids: tuple[int, ...],
    ) -> np.ndarray:
        if x.ndim != 3 or x.shape[1] != len(channel_ids):
            raise ValueError(
                f"input/channel mismatch for {cell}: shape={x.shape}, "
                f"channel_ids={channel_ids}"
            )
        for local_i, channel_id in enumerate(channel_ids):
            center = self.center[cell][channel_id]
            scale = self.scale[cell][channel_id]
            if not np.isfinite(center) or not np.isfinite(scale) or scale <= 0:
                raise ValueError(
                    f"invalid input scaler for {cell}/channel{channel_id}: "
                    f"center={center}, scale={scale}"
                )
            x[:, local_i, :] -= center
            x[:, local_i, :] /= scale
        return x

    def as_dict(self) -> dict:
        payload = {
            "method": self.method,
            "center": {
                cell: {str(channel): value for channel, value in values.items()}
                for cell, values in self.center.items()
            },
            "scale": {
                cell: {str(channel): value for channel, value in values.items()}
                for cell, values in self.scale.items()
            },
            "provenance": self.provenance,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        payload["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return payload


def h5_path(cell: str, variant: str = "unified") -> Path:
    return ROOT / H5_TEMPLATE.format(cell=cell, variant=variant)


CACHE_DIR = ROOT / "data/processed/cache"


def _channel_suffix(epi_channels: tuple[int, ...]) -> str:
    """Filename discriminator so a channel-ablation subset (e.g. RAD21 dropped)
    never collides with, or is mistaken for, the full-6-channel cache. Without
    this, every non-default --drop-channel run would silently miss the cache
    and fall back to a slow uncached H5 fancy-index read (minutes per load,
    dominating the wall-clock cost of a 32-run ablation sweep).
    """
    if tuple(epi_channels) == EPI_CHANNELS:
        return ""
    dropped = sorted(set(EPI_CHANNELS) - set(epi_channels))
    return "_drop" + "-".join(str(i) for i in dropped)


def cache_path(
    cell: str, variant: str = "unified", epi_channels: tuple[int, ...] = EPI_CHANNELS
) -> Path:
    suffix = _channel_suffix(epi_channels)
    name = f"{cell}{suffix}.npz" if variant == "unified" else f"{variant}_{cell}{suffix}.npz"
    return CACHE_DIR / name


def build_cell_cache(
    cell: str, variant: str = "unified", epi_channels: tuple[int, ...] = EPI_CHANNELS
) -> Path:
    """Read the per-cell HDF5 once and write a compact float16 cache of the
    requested epigenomic channels plus the small index arrays. Makes later
    loads ~100x faster than repeated H5 fancy-index reads.
    """
    path = h5_path(cell, variant)
    if not path.exists():
        raise FileNotFoundError(f"missing HDF5 for {cell}: {path}")
    with h5py.File(path, "r") as f:
        x6 = f["X_coarse"][:, list(epi_channels), :].astype(np.float16)
        y = f["y"][:].astype(np.float32)
        split = f["split_id"][:].astype(np.int8)
        valid = f["valid_mask"][:].astype(bool)
        chrom = f["chrom_id"][:].astype(np.int16)
        pos = f["sample_pos"][:].astype(np.int64)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = cache_path(cell, variant, epi_channels)
    np.savez(
        out,
        x6=x6,
        y=y,
        split=split,
        valid=valid,
        chrom=chrom,
        pos=pos,
        h5_mtime=np.float64(path.stat().st_mtime),
    )
    return out


def _rows_for_split(f: h5py.File, want: int, config: DataConfig) -> np.ndarray:
    """Return valid row indices for a stored or runtime chromosome split."""
    tgt = _custom_target_chroms(want, config)
    valid = f["valid_mask"][:].astype(bool)
    if tgt is None:
        return np.nonzero((f["split_id"][:] == want) & valid)[0]
    chrom = f["chrom_id"][:]
    return np.nonzero(np.isin(chrom, sorted(tgt)) & valid)[0]


def _proportional_window_quotas(
    counts_by_chrom: dict[int, int], total_windows: int
) -> dict[int, int]:
    """Allocate deterministic, approximately proportional per-chromosome quotas.

    When the budget permits, every represented training chromosome receives at
    least one window.  Remaining windows follow row-count proportions with a
    largest-remainder allocation and never exceed the available rows.
    """
    counts = {int(chrom): int(count) for chrom, count in counts_by_chrom.items() if count > 0}
    if not counts:
        raise ValueError("cannot allocate scaler windows from an empty train split")
    total_windows = min(int(total_windows), sum(counts.values()))
    if total_windows <= 0:
        raise ValueError("total_windows must be positive")

    chroms = sorted(counts)
    quota = {chrom: 0 for chrom in chroms}
    if total_windows >= len(chroms):
        for chrom in chroms:
            quota[chrom] = 1
    else:
        # This branch is used only for tiny tests or deliberately tiny budgets.
        for chrom in sorted(chroms, key=lambda c: (-counts[c], c))[:total_windows]:
            quota[chrom] = 1
        return quota

    remaining = total_windows - sum(quota.values())
    if remaining == 0:
        return quota

    weight_total = float(sum(counts.values()))
    desired = {chrom: remaining * counts[chrom] / weight_total for chrom in chroms}
    for chrom in chroms:
        add = min(counts[chrom] - quota[chrom], int(np.floor(desired[chrom])))
        quota[chrom] += max(0, add)
    remaining = total_windows - sum(quota.values())

    order = sorted(
        chroms,
        key=lambda chrom: (-(desired[chrom] - np.floor(desired[chrom])), chrom),
    )
    while remaining > 0:
        progressed = False
        for chrom in order:
            if quota[chrom] < counts[chrom]:
                quota[chrom] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            raise RuntimeError("failed to allocate requested scaler sample windows")
    return quota


def _even_rows_within_chrom(
    train_rows: np.ndarray,
    train_chrom: np.ndarray,
    max_windows: int,
) -> tuple[np.ndarray, dict[int, int]]:
    """Select ordered, evenly spaced rows with chromosome-proportional quotas."""
    unique, counts = np.unique(train_chrom, return_counts=True)
    counts_by_chrom = {int(chrom): int(count) for chrom, count in zip(unique, counts)}
    quota = _proportional_window_quotas(counts_by_chrom, max_windows)
    selected = []
    selected_counts = {}
    for chrom in sorted(quota):
        chrom_rows = train_rows[train_chrom == chrom]
        n_take = quota[chrom]
        if n_take == 0:
            continue
        local = np.linspace(0, len(chrom_rows) - 1, num=n_take, dtype=np.int64)
        rows = chrom_rows[local]
        if len(np.unique(rows)) != n_take:
            raise RuntimeError(f"duplicate scaler sample rows for chromosome {chrom}")
        selected.append(rows)
        selected_counts[int(chrom)] = int(n_take)
    output = np.sort(np.concatenate(selected).astype(np.int64))
    return output, selected_counts


def _fit_cell_input_standardizer(cell: str, config: DataConfig) -> tuple[
    dict[int, float], dict[int, float], dict
]:
    """Fit train-only RobustScaler parameters in the stored HDF5 coordinate."""
    path = h5_path(cell, config.variant)
    if not path.exists():
        raise FileNotFoundError(f"missing HDF5 for {cell}: {path}")
    with h5py.File(path, "r") as f:
        train_rows = _rows_for_split(f, SPLIT_ID["train"], config)
        if train_rows.size == 0:
            raise ValueError(f"empty training split while fitting input scaler for {cell}")
        chrom_all = f["chrom_id"][:].astype(np.int16)
        train_chrom = chrom_all[train_rows]
        val_rows = _rows_for_split(f, SPLIT_ID["val"], config)
        test_rows = _rows_for_split(f, SPLIT_ID["test"], config)
        val_chroms = sorted(int(value) for value in np.unique(chrom_all[val_rows]))
        test_chroms = sorted(int(value) for value in np.unique(chrom_all[test_rows]))
        coarse_bins = int(f["X_coarse"].shape[-1])
        max_windows = max(
            1,
            int(np.ceil(config.input_scaler_max_values_per_channel / coarse_bins)),
        )
        sample_rows, counts_by_chrom = _even_rows_within_chrom(
            train_rows, train_chrom, max_windows
        )
        # Always fit all original epigenomic channels.  A dropped-channel run
        # therefore reuses bit-identical parameters for every retained channel.
        sample = np.asarray(
            f["X_coarse"][sample_rows][:, list(EPI_CHANNELS), :],
            dtype=np.float32,
        )
    if not np.isfinite(sample).all():
        raise ValueError(f"non-finite HDF5 scaler samples for {cell}")

    center: dict[int, float] = {}
    scale: dict[int, float] = {}
    for local_i, channel_id in enumerate(EPI_CHANNELS):
        values = sample[:, local_i, :].reshape(-1, 1)
        scaler = RobustScaler().fit(values)
        center[channel_id] = float(np.asarray(scaler.center_).reshape(-1)[0])
        scale[channel_id] = float(np.asarray(scaler.scale_).reshape(-1)[0])
        if scale[channel_id] <= 0 or not np.isfinite(scale[channel_id]):
            raise ValueError(
                f"invalid fitted scale for {cell}/channel{channel_id}: {scale[channel_id]}"
            )

    stat = path.stat()
    train_chroms = sorted(int(value) for value in np.unique(train_chrom))
    provenance = {
        "h5_path": path.relative_to(ROOT).as_posix(),
        "h5_size_bytes": int(stat.st_size),
        "h5_mtime_ns": int(stat.st_mtime_ns),
        "train_chrom_ids": train_chroms,
        "val_chrom_ids": val_chroms,
        "test_chrom_ids": test_chroms,
        "sample_windows": int(sample.shape[0]),
        "values_per_channel": int(sample.shape[0] * sample.shape[-1]),
        "sample_windows_by_chrom": {
            str(chrom): int(count) for chrom, count in counts_by_chrom.items()
        },
        "max_values_per_channel": int(config.input_scaler_max_values_per_channel),
        "stored_coordinate": "build-time RobustScaler output",
    }
    return center, scale, provenance


def _input_scaler_key(cell: str, config: DataConfig) -> dict:
    return {
        "method": INPUT_SCALER_METHOD,
        "cell": cell,
        "variant": config.variant,
        "val_chroms": list(config.val_chroms) if config.val_chroms is not None else None,
        "test_chroms": list(config.test_chroms) if config.test_chroms is not None else None,
        "max_values_per_channel": config.input_scaler_max_values_per_channel,
    }


def _input_scaler_manifest_path(
    cell: str, config: DataConfig, *, root: Path | None = None
) -> Path:
    key = _input_scaler_key(cell, config)
    digest = hashlib.sha256(
        json.dumps(key, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    base = ROOT if root is None else root
    return base / "data/processed/input_scalers" / f"{cell}_{config.variant}_{digest}.json"


def _load_cached_input_scaler(
    cell: str, config: DataConfig
) -> tuple[dict[int, float], dict[int, float], dict] | None:
    manifest = _input_scaler_manifest_path(cell, config)
    if not manifest.exists():
        return None
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    stored_digest = payload.get("sha256")
    digest_payload = {key: value for key, value in payload.items() if key != "sha256"}
    observed_digest = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if stored_digest != observed_digest:
        return None
    if payload.get("method") != INPUT_SCALER_METHOD:
        return None
    if payload.get("config_key") != _input_scaler_key(cell, config):
        return None
    path = h5_path(cell, config.variant)
    if not path.exists():
        return None
    stat = path.stat()
    provenance = dict(payload.get("provenance", {}))
    if (
        provenance.get("h5_path") != path.relative_to(ROOT).as_posix()
        or int(provenance.get("h5_size_bytes", -1)) != int(stat.st_size)
        or int(provenance.get("h5_mtime_ns", -1)) != int(stat.st_mtime_ns)
    ):
        return None
    center = {int(key): float(value) for key, value in payload["center"].items()}
    scale = {int(key): float(value) for key, value in payload["scale"].items()}
    if set(center) != set(EPI_CHANNELS) or set(scale) != set(EPI_CHANNELS):
        return None
    provenance["input_scaler_manifest_path"] = manifest.relative_to(ROOT).as_posix()
    provenance["input_scaler_manifest_sha256"] = stored_digest
    return center, scale, provenance


def _save_input_scaler_manifest(
    cell: str,
    config: DataConfig,
    center: dict[int, float],
    scale: dict[int, float],
    provenance: dict,
) -> None:
    manifest = _input_scaler_manifest_path(cell, config)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": INPUT_SCALER_METHOD,
        "cell": cell,
        "variant": config.variant,
        "config_key": _input_scaler_key(cell, config),
        "center": {str(key): value for key, value in center.items()},
        "scale": {str(key): value for key, value in scale.items()},
        "provenance": provenance,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    temporary = manifest.with_suffix(f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, manifest)


def fit_input_standardizer(
    config: DataConfig,
    cells: tuple[str, ...] | None = None,
) -> InputStandardizer | None:
    """Fit deterministic train-only input scalers, or return None in legacy mode."""
    if config.input_scaling == "legacy_h5":
        return None
    selected_cells = cells or config.cells
    centers: dict[str, dict[int, float]] = {}
    scales: dict[str, dict[int, float]] = {}
    provenance: dict[str, dict] = {}
    for cell in selected_cells:
        cached = _load_cached_input_scaler(cell, config)
        if cached is None:
            if os.environ.get("EPIINSULA_REQUIRE_FROZEN_SCALERS") == "1":
                raise RuntimeError(
                    f"missing or invalid frozen input scaler for {cell}; refusing to recompute"
                )
            cached = _fit_cell_input_standardizer(cell, config)
            _save_input_scaler_manifest(cell, config, *cached)
            cached = _load_cached_input_scaler(cell, config)
            if cached is None:
                raise RuntimeError(f"failed to reload input scaler manifest for {cell}")
        centers[cell], scales[cell], provenance[cell] = cached
    return InputStandardizer(center=centers, scale=scales, provenance=provenance)


def _read_split_raw(
    cell: str, want: int, config: DataConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (coarse_raw, y, chrom, pos) for one split from cache if available."""
    cp = cache_path(cell, config.variant, config.epi_channels)
    hp = h5_path(cell, config.variant)
    if config.input_source == "cache_float16" and cp.exists():
        with np.load(cp) as d:
            cache_mtime = float(d["h5_mtime"]) if "h5_mtime" in d.files else -1.0
            fresh = (not hp.exists()) or hp.stat().st_mtime <= cache_mtime + 1.0
            if fresh:
                tgt = _custom_target_chroms(want, config)
                if tgt is None:
                    rows = np.nonzero((d["split"] == want) & d["valid"])[0]
                else:
                    rows = np.nonzero(np.isin(d["chrom"], list(tgt)) & d["valid"])[0]
                coarse = d["x6"][rows].astype(np.float32)
                y = d["y"][rows].astype(np.float32)
                chrom = d["chrom"][rows].astype(np.int16)
                pos = d["pos"][rows].astype(np.int64)
                return coarse, y, chrom, pos
    path = h5_path(cell, config.variant)
    if not path.exists():
        raise FileNotFoundError(f"missing HDF5 for {cell}: {path}")
    with h5py.File(path, "r") as f:
        rows = _rows_for_split(f, want, config)
        coarse = f["X_coarse"][rows][:, list(config.epi_channels), :].astype(np.float32)
        y = f["y"][rows].astype(np.float32)
        chrom = f["chrom_id"][rows].astype(np.int16)
        pos = f["sample_pos"][rows].astype(np.int64)
    return coarse, y, chrom, pos


def _read_split_targets(
    cell: str, want: int, config: DataConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return target/index arrays without materializing the large input tensor."""
    cp = cache_path(cell, config.variant, config.epi_channels)
    hp = h5_path(cell, config.variant)
    if config.input_source == "cache_float16" and cp.exists():
        with np.load(cp) as d:
            cache_mtime = float(d["h5_mtime"]) if "h5_mtime" in d.files else -1.0
            fresh = (not hp.exists()) or hp.stat().st_mtime <= cache_mtime + 1.0
            if fresh:
                tgt = _custom_target_chroms(want, config)
                if tgt is None:
                    rows = np.nonzero((d["split"] == want) & d["valid"])[0]
                else:
                    rows = np.nonzero(
                        np.isin(d["chrom"], sorted(tgt)) & d["valid"]
                    )[0]
                return (
                    d["y"][rows].astype(np.float32),
                    d["chrom"][rows].astype(np.int16),
                    d["pos"][rows].astype(np.int64),
                )
    if not hp.exists():
        raise FileNotFoundError(f"missing HDF5 for {cell}: {hp}")
    with h5py.File(hp, "r") as f:
        rows = _rows_for_split(f, want, config)
        return (
            f["y"][rows].astype(np.float32),
            f["chrom_id"][rows].astype(np.int16),
            f["sample_pos"][rows].astype(np.int64),
        )


def _transform_inputs(
    x: np.ndarray,
    config: DataConfig,
    cell: str,
    input_standardizer: InputStandardizer | None,
) -> np.ndarray:
    """Apply split-aware scaling, then arcsinh-compress heavy tails and clip."""
    if config.input_scaling == "train_robust":
        if input_standardizer is None:
            raise ValueError("train_robust input scaling requires a fitted standardizer")
        x = input_standardizer.transform(cell, x, config.epi_channels)
    elif input_standardizer is not None:
        raise ValueError("legacy_h5 mode must not receive an input standardizer")
    if config.use_arcsinh:
        x = np.arcsinh(x)
    np.clip(x, -config.input_clip, config.input_clip, out=x)
    return x


def load_cell_split(
    cell: str,
    split: str,
    config: DataConfig,
    input_standardizer: InputStandardizer | None = None,
) -> dict[str, np.ndarray]:
    """Load one cell's loci for one split, valid-masked, six epigenomic channels.

    Reads from the compact float16 cache when present (see ``build_cell_cache``),
    otherwise falls back to the HDF5.
    """
    if split not in SPLIT_ID:
        raise ValueError(f"unknown split: {split}")
    want = SPLIT_ID[split]
    if config.input_scaling == "train_robust" and input_standardizer is None:
        input_standardizer = fit_input_standardizer(config, cells=(cell,))
    coarse, y, chrom, pos = _read_split_raw(cell, want, config)
    coarse = _transform_inputs(coarse, config, cell, input_standardizer)
    if not np.isfinite(coarse).all():
        raise ValueError(f"non-finite inputs after transform for {cell}/{split}")
    if not np.isfinite(y).all():
        raise ValueError(f"non-finite target for {cell}/{split}")
    return {"x": coarse, "y": y, "chrom": chrom, "pos": pos}


def fit_y_standardizer(config: DataConfig) -> YStandardizer:
    """Fit a per-cell IS standardizer on the TRAIN split only (no val/test peeking)."""
    mean: dict[str, float] = {}
    std: dict[str, float] = {}
    for cell in config.cells:
        y_raw, _, _ = _read_split_targets(cell, SPLIT_ID["train"], config)
        y = y_raw.astype(np.float64)
        mean[cell] = float(y.mean())
        std[cell] = float(y.std() + 1e-8)
    return YStandardizer(mean=mean, std=std)


class ISWindowDataset(Dataset):
    """Per-cell window dataset for DIRECT within-cell insulation-score regression.

    The headline setup is strictly single-cell: one model per cell line, trained
    and tested on the SAME cell with held-out chromosomes. There is no cross-cell
    training and no transfer evaluation of any kind (no leave-one-cell-out, no
    pooling-to-transfer, no train-cell x eval-cell matrix). The class accepts a
    tuple of cells only for mechanical convenience; the project always passes a
    single cell.
    """

    def __init__(
        self,
        split: str,
        config: DataConfig,
        standardizer: YStandardizer,
        input_standardizer: InputStandardizer | None,
    ) -> None:
        self.split = split
        self.config = config
        self.standardizer = standardizer
        xs, ys_std, ys_raw, cells, chroms, poss = [], [], [], [], [], []
        for cell_index, cell in enumerate(config.cells):
            part = load_cell_split(
                cell,
                split,
                config,
                input_standardizer=input_standardizer,
            )
            xs.append(part["x"])
            ys_raw.append(part["y"])
            ys_std.append(standardizer.encode(cell, part["y"]).astype(np.float32))
            cells.append(np.full(part["y"].shape[0], cell_index, dtype=np.int16))
            chroms.append(part["chrom"])
            poss.append(part["pos"])
        if len(xs) == 1:
            # Avoid a second multi-GB copy for the canonical per-cell route.
            self.x = xs[0].astype(np.float32, copy=False)
            self.y_std = ys_std[0].astype(np.float32, copy=False)
            self.y_raw = ys_raw[0].astype(np.float32, copy=False)
            self.cell = cells[0]
            self.chrom = chroms[0]
            self.pos = poss[0]
        else:
            self.x = np.concatenate(xs).astype(np.float32, copy=False)
            self.y_std = np.concatenate(ys_std).astype(np.float32, copy=False)
            self.y_raw = np.concatenate(ys_raw).astype(np.float32, copy=False)
            self.cell = np.concatenate(cells)
            self.chrom = np.concatenate(chroms)
            self.pos = np.concatenate(poss)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "x": torch.from_numpy(self.x[index]),
            "y_std": torch.tensor(self.y_std[index]),
            "y_raw": torch.tensor(self.y_raw[index]),
            "cell": torch.tensor(int(self.cell[index])),
            "chrom": torch.tensor(int(self.chrom[index])),
        }


@dataclass(frozen=True)
class DatasetBundle:
    train: ISWindowDataset
    val: ISWindowDataset
    test: ISWindowDataset
    standardizer: YStandardizer
    input_standardizer: InputStandardizer | None
    config: DataConfig


def build_datasets(config: DataConfig | None = None) -> DatasetBundle:
    config = config or DataConfig()
    input_standardizer = fit_input_standardizer(config)
    standardizer = fit_y_standardizer(config)
    return DatasetBundle(
        train=ISWindowDataset("train", config, standardizer, input_standardizer),
        val=ISWindowDataset("val", config, standardizer, input_standardizer),
        test=ISWindowDataset("test", config, standardizer, input_standardizer),
        standardizer=standardizer,
        input_standardizer=input_standardizer,
        config=config,
    )
