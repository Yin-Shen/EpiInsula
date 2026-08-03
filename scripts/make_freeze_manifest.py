#!/usr/bin/env python3
"""Freeze public source, processed HDF5 identities and train-only scalers.

Run this after building the four ``win1m`` HDF5 files and precomputing all
fold/cell input scalers. Source, scaler and processed HDF5 files are SHA-256
hashed. HDF5 byte size and nanosecond mtime are also recorded for inexpensive
identity checks between training jobs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from epiinsula.data import DataConfig, _input_scaler_manifest_path  # noqa: E402
from make_cv_manifest import CELLS, FOLDS  # noqa: E402

DEFAULT_OUTPUT = ROOT / "results/freeze_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_record(path: Path, root: Path, *, include_hash: bool) -> dict:
    resolved = path.resolve(strict=True)
    relative = resolved.relative_to(root.resolve(strict=True)).as_posix()
    stat = resolved.stat()
    record = {
        "path": relative,
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if include_hash:
        record["sha256"] = sha256(resolved)
    return record


def source_paths(root: Path) -> list[Path]:
    paths = []
    for pattern in (
        "*.py",
        "epiinsula/**/*.py",
        "scripts/*.py",
        "tests/**/*.py",
        "configs/*.yaml",
    ):
        paths.extend(path for path in root.glob(pattern) if path.is_file())
    for name in (
        "README.md",
        "DATA_DOWNLOAD.md",
        "DATA_LICENSE.md",
        "LICENSE",
        "download_data.sh",
        "requirements.txt",
        "requirements-dev.txt",
    ):
        path = root / name
        if path.is_file():
            paths.append(path)
    return sorted(set(paths), key=lambda path: path.relative_to(root).as_posix())


def expected_scaler_paths(root: Path, variant: str) -> list[Path]:
    paths = []
    for fold in sorted(FOLDS):
        split = FOLDS[fold]
        for cell in CELLS:
            config = DataConfig(
                cells=(cell,),
                variant=variant,
                val_chroms=tuple(split["val"]),
                test_chroms=tuple(split["test"]),
                input_scaling="train_robust",
                input_source="h5_float32",
            )
            paths.append(_input_scaler_manifest_path(cell, config, root=root))
    if len(set(paths)) != len(CELLS) * len(FOLDS):
        raise RuntimeError("fold/cell scaler paths are not unique")
    return sorted(paths, key=lambda path: path.relative_to(root).as_posix())


def build_manifest(root: Path, variant: str) -> dict:
    sources = source_paths(root)
    if not sources:
        raise FileNotFoundError(f"no public source files found under {root}")
    source_files = {
        path.relative_to(root).as_posix(): relative_record(
            path, root, include_hash=True
        )
        for path in sources
    }

    input_files = {}
    for cell in CELLS:
        path = root / f"data/processed/joint_v8_{cell}_{variant}.h5"
        if not path.is_file():
            raise FileNotFoundError(f"missing processed HDF5: {path}")
        input_files[cell] = relative_record(path, root, include_hash=True)

    scalers = expected_scaler_paths(root, variant)
    missing_scalers = [path for path in scalers if not path.is_file()]
    if missing_scalers:
        rendered = ", ".join(path.name for path in missing_scalers)
        raise FileNotFoundError(
            f"missing {len(missing_scalers)} expected fold/cell scaler manifest(s): "
            f"{rendered}; run scripts/prepare_scalers.py"
        )
    derived_files = {
        path.relative_to(root).as_posix(): relative_record(
            path, root, include_hash=True
        )
        for path in scalers
    }

    payload = {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "variant": variant,
        "source_files": source_files,
        "input_files": input_files,
        "derived_files": derived_files,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="win1m")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if output.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing manifest: {output}")
    payload = build_manifest(ROOT, args.variant)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {output} source={len(payload['source_files'])} "
        f"inputs={len(payload['input_files'])} scalers={len(payload['derived_files'])} "
        f"sha256={payload['manifest_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
