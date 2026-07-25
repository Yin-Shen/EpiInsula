from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from epiinsula.config import project_root, resolve_path


def split_index_path(cfg: dict[str, Any]) -> Path | None:
    value = cfg.get("paths", {}).get("split_index")
    if not value:
        return None
    return resolve_path(value, project_root())


def effective_split_ids(h5: h5py.File, cfg: dict[str, Any] | None = None) -> np.ndarray:
    if cfg is None:
        return h5["split_id"][:].astype(np.int16)
    path = split_index_path(cfg)
    if path is None:
        return h5["split_id"][:].astype(np.int16)
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as payload:
        split = payload["split_id"].astype(np.int16)
    expected = int(h5["y"].shape[0])
    if int(split.shape[0]) != expected:
        raise ValueError(f"split index length mismatch: got {split.shape[0]} expected {expected}")
    return split


def ignored_split_name(cfg: dict[str, Any]) -> str:
    return str(cfg.get("splits", {}).get("ignored_split_name", "ignored"))


def expected_split_name(cell: str, chrom: str, cfg: dict[str, Any]) -> str | None:
    ignored = ignored_split_name(cfg)
    loco = set(cfg["splits"]["loco_holdout_cell_lines"])
    if cell in loco:
        loco_test_chroms = cfg["splits"].get("loco_test_chroms")
        if loco_test_chroms is None:
            return "test_loco"
        if str(loco_test_chroms).lower() == "all":
            return "test_loco"
        if chrom in set(loco_test_chroms):
            return "test_loco"
        return ignored if ignored in cfg["split_ids"] else None
    if chrom in set(cfg["splits"]["train_chroms"]):
        return "train"
    if chrom in set(cfg["splits"]["val_chroms"]):
        return "val"
    if chrom in set(cfg["splits"]["test_chroms"]):
        return "test_id"
    return ignored if ignored in cfg["split_ids"] else None
