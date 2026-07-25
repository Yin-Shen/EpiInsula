"""Plumbing tests for the DeepIS-Direct data layer.

These run against whichever per-cell HDF5 files already exist on disk (schema is
identical across the contaminated and rebuilt versions, so they validate the
loader plumbing regardless). They check shape, finiteness, the per-cell target
standardizer, and — most importantly — that train/val/test chromosomes are
disjoint (the core leakage control).
"""
from __future__ import annotations

import numpy as np
import pytest

from src.deepis_direct.data import (
    DataConfig,
    build_datasets,
    fit_y_standardizer,
    h5_path,
    load_cell_split,
)

PLUMBING_CELL = "imr90"
pytestmark = pytest.mark.skipif(
    not h5_path(PLUMBING_CELL).exists(),
    reason=f"{h5_path(PLUMBING_CELL)} not present",
)


def _single_cell_config() -> DataConfig:
    # Plumbing checks reproduce the historical HDF5 coordinate and avoid a
    # multi-GB scaler-fit read in every test.  Split-aware scaling has its own
    # synthetic leakage/equivalence tests in test_deepis_direct_train_scaler.py.
    return DataConfig(
        cells=(PLUMBING_CELL,),
        input_scaling="legacy_h5",
        input_source="cache_float16",
    )


def test_load_shapes_and_finite() -> None:
    config = _single_cell_config()
    part = load_cell_split(PLUMBING_CELL, "train", config)
    assert part["x"].ndim == 3
    assert part["x"].shape[1] == 6  # six epigenomic channels
    assert part["x"].shape[2] == 500
    assert np.isfinite(part["x"]).all()
    assert np.isfinite(part["y"]).all()


def test_splits_nonempty() -> None:
    bundle = build_datasets(_single_cell_config())
    assert len(bundle.train) > 0
    assert len(bundle.val) > 0
    assert len(bundle.test) > 0


def test_train_val_test_chromosomes_disjoint() -> None:
    config = _single_cell_config()
    chroms = {
        split: set(np.unique(load_cell_split(PLUMBING_CELL, split, config)["chrom"]))
        for split in ("train", "val", "test")
    }
    assert chroms["train"].isdisjoint(chroms["val"])
    assert chroms["train"].isdisjoint(chroms["test"])
    assert chroms["val"].isdisjoint(chroms["test"])


def test_standardizer_centers_train_target() -> None:
    config = _single_cell_config()
    std = fit_y_standardizer(config)
    train = load_cell_split(PLUMBING_CELL, "train", config)
    z = std.encode(PLUMBING_CELL, train["y"])
    assert abs(float(z.mean())) < 1e-3
    assert abs(float(z.std()) - 1.0) < 1e-2


def test_standardizer_roundtrip() -> None:
    config = _single_cell_config()
    std = fit_y_standardizer(config)
    y = load_cell_split(PLUMBING_CELL, "val", config)["y"]
    back = std.decode(PLUMBING_CELL, std.encode(PLUMBING_CELL, y))
    assert np.allclose(back, y, atol=1e-4)


def test_dataset_item_keys() -> None:
    bundle = build_datasets(_single_cell_config())
    item = bundle.train[0]
    assert set(item) == {"x", "y_std", "y_raw", "cell", "chrom"}
    assert tuple(item["x"].shape) == (6, 500)
