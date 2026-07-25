#!/usr/bin/env python3
"""Hash and freeze code plus immutable inputs for clean outer-CV runs."""
from __future__ import annotations

import os

import datetime as dt
import hashlib
import json
import platform
from pathlib import Path

import h5py
import numpy as np
import torch

from scripts.deepis_direct.make_clean_outer_manifest import FOLDS


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
OUT = ROOT / "results/deepis_direct/clean_outer_cv/freeze_manifest.json"
CELLS = ("h1hesc", "gm12878", "imr90", "k562")
SOURCE_FILES = (
    "src/deepis_direct/train.py",
    "src/deepis_direct/data.py",
    "src/deepis_direct/model.py",
    "scripts/deepis_direct/make_clean_outer_manifest.py",
    "scripts/deepis_direct/run_clean_outer_queue.py",
)
INPUT_FILES = tuple(f"data/processed/joint_v8_{cell}_win1m.h5" for cell in CELLS)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(relative: str, include_hash: bool = True) -> dict:
    path = ROOT / relative
    stat = path.stat()
    record = {
        "path": relative,
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if include_hash:
        record["sha256"] = sha256(path)
    return record


def design_digest() -> str:
    design = {str(fold): {key: list(value) for key, value in split.items()}
              for fold, split in FOLDS.items()}
    return hashlib.sha256(
        json.dumps(design, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def main() -> int:
    source = {}
    for relative in SOURCE_FILES:
        print(f"hash source {relative}", flush=True)
        source[relative] = file_record(relative)
    inputs = {}
    for relative in INPUT_FILES:
        print(f"hash input {relative}", flush=True)
        inputs[relative] = file_record(relative)
    h5_schema = {}
    for cell in CELLS:
        relative = f"data/processed/joint_v8_{cell}_win1m.h5"
        with h5py.File(ROOT / relative, "r") as h5:
            h5_schema[cell] = {
                "X_coarse_shape": list(h5["X_coarse"].shape),
                "y_shape": list(h5["y"].shape),
                "config_path_attr": str(h5.attrs.get("config_path", "")),
            }
    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "purpose": "immutable code/input identity for retrospective clean full-autosome OOF",
        "scientific_status": "retrospective internal OOF, not prospective blind validation",
        "source_files": source,
        "input_files": inputs,
        "h5_schema": h5_schema,
        "fold_design_sha256": design_digest(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT} sha256={payload['manifest_sha256']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
