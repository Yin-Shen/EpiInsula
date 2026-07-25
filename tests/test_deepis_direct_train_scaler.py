"""Unit tests for split-aware Direct input scaling.

These tests use a tiny synthetic HDF5 and do not depend on project data.  They
exercise the scientific contract: the second scaler cancels an arbitrary old
affine RobustScaler, sees training chromosomes only, and preserves original
channel identities through ablations.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from sklearn.preprocessing import RobustScaler

import src.deepis_direct.data as data
from src.deepis_direct.data import (
    DataConfig,
    EPI_CHANNELS,
    fit_input_standardizer,
    input_scaling_from_record,
    input_source_from_record,
)


def _write_toy_h5(root: Path) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    path = root / "data/processed/joint_v8_toy_toy.h5"
    path.parent.mkdir(parents=True)
    chrom = np.repeat(np.arange(4, dtype=np.int16), 3)
    n, bins = len(chrom), 4
    raw = np.empty((n, 11, bins), dtype=np.float32)
    old_params: list[tuple[float, float]] = []
    row = np.arange(n, dtype=np.float32)[:, None]
    offset = np.arange(bins, dtype=np.float32)[None, :] / 10.0
    for channel in range(11):
        raw[:, channel, :] = 0.7 * row + offset + channel * 1.3
        old_params.append((3.0 + channel, 1.5 + channel / 4.0))
    stored = raw.copy()
    for channel, (center, scale) in enumerate(old_params):
        stored[:, channel, :] = (stored[:, channel, :] - center) / scale
    with h5py.File(path, "w") as h5:
        h5.create_dataset("X_coarse", data=stored)
        h5.create_dataset("y", data=np.linspace(-1, 1, n, dtype=np.float32))
        h5.create_dataset("split_id", data=np.zeros(n, dtype=np.int8))
        h5.create_dataset("valid_mask", data=np.ones(n, dtype=bool))
        h5.create_dataset("chrom_id", data=chrom)
        h5.create_dataset("sample_pos", data=np.arange(n, dtype=np.int64) * 10_000)
    return raw, chrom, old_params


def _config(channels: tuple[int, ...] = EPI_CHANNELS) -> DataConfig:
    return DataConfig(
        cells=("toy",),
        variant="toy",
        val_chroms=(2,),
        test_chroms=(3,),
        epi_channels=channels,
        input_scaling="train_robust",
        input_scaler_max_values_per_channel=10_000,
    )


def test_second_robust_scaler_cancels_old_affine_scaler(tmp_path, monkeypatch) -> None:
    raw, chrom, old_params = _write_toy_h5(tmp_path)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path / "cache")
    fitted = fit_input_standardizer(_config())
    assert fitted is not None

    train = np.isin(chrom, [0, 1])
    stored = raw.copy()
    for channel, (old_center, old_scale) in enumerate(old_params):
        stored[:, channel, :] = (stored[:, channel, :] - old_center) / old_scale
    transformed = fitted.transform("toy", stored[:, :6, :].copy(), EPI_CHANNELS)

    for channel in EPI_CHANNELS:
        direct = RobustScaler().fit(raw[train, channel, :].reshape(-1, 1))
        expected = direct.transform(raw[:, channel, :].reshape(-1, 1)).reshape(
            len(raw), -1
        )
        np.testing.assert_allclose(
            transformed[:, channel, :], expected, rtol=1e-6, atol=1e-6
        )


def test_test_values_cannot_change_train_scaler(tmp_path, monkeypatch) -> None:
    _, chrom, _ = _write_toy_h5(tmp_path)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path / "cache")
    before = fit_input_standardizer(_config())
    assert before is not None

    path = data.h5_path("toy", "toy")
    with h5py.File(path, "r+") as h5:
        values = h5["X_coarse"][:]
        values[np.isin(chrom, [2, 3]), :6, :] += 100_000.0
        h5["X_coarse"][:] = values
    after_test_change = fit_input_standardizer(_config())
    assert after_test_change is not None
    assert before.center == after_test_change.center
    assert before.scale == after_test_change.scale

    with h5py.File(path, "r+") as h5:
        values = h5["X_coarse"][:]
        values[np.isin(chrom, [0, 1]), :6, :] *= 3.0
        h5["X_coarse"][:] = values
    after_train_change = fit_input_standardizer(_config())
    assert after_train_change is not None
    assert before.scale != after_train_change.scale


def test_channel_ablation_reuses_original_channel_parameters(tmp_path, monkeypatch) -> None:
    _write_toy_h5(tmp_path)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path / "cache")
    full = fit_input_standardizer(_config())
    dropped = fit_input_standardizer(_config((0, 1, 3, 4, 5)))
    assert full is not None and dropped is not None
    assert full.center == dropped.center
    assert full.scale == dropped.scale
    assert full.provenance["toy"]["train_chrom_ids"] == [0, 1]
    assert set(full.provenance["toy"]["sample_windows_by_chrom"]) == {"0", "1"}


def test_missing_checkpoint_field_is_explicitly_legacy() -> None:
    assert input_scaling_from_record({"variant": "win1m"}) == "legacy_h5"
    assert input_scaling_from_record({"input_scaling": "train_robust"}) == "train_robust"
    assert input_source_from_record({"variant": "win1m"}) == "cache_float16"
    assert input_source_from_record({"input_source": "h5_float32"}) == "h5_float32"
