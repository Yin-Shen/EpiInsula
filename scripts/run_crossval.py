#!/usr/bin/env python3
"""Resumable single-GPU runner for the frozen clean outer-CV manifest."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path


import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_cv_manifest import (
    CELLS,
    FOLDS,
    SEEDS,
    OUT as MANIFEST,
    ROOT,
    expected_status,
    main as refresh_manifest,
)
from make_freeze_manifest import expected_scaler_paths, source_paths


LOG_DIR = ROOT / "logs/clean_outer_cv"
EVENTS = LOG_DIR / "events.jsonl"
FREEZE = ROOT / "results/freeze_manifest.json"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def emit(event: dict) -> None:
    event = {"time_utc": now(), **event}
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with EVENTS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")
    print(json.dumps(event, sort_keys=True), flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_freeze(path: Path, *, verify_input_hashes: bool = True) -> str:
    if not path.exists():
        raise SystemExit(
            f"missing freeze manifest: {path}; run scripts/make_freeze_manifest.py "
            "after scripts/prepare_scalers.py"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise SystemExit(f"unsupported freeze-manifest schema: {payload.get('schema_version')}")
    if payload.get("variant") != "win1m":
        raise SystemExit("cross-validation requires a win1m freeze manifest")
    stored = payload.get("manifest_sha256")
    base = {key: value for key, value in payload.items() if key != "manifest_sha256"}
    observed = hashlib.sha256(
        json.dumps(base, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if stored != observed:
        raise SystemExit("freeze manifest digest mismatch")
    source_records = payload.get("source_files")
    input_records = payload.get("input_files")
    derived_records = payload.get("derived_files")
    if not all(isinstance(group, dict) for group in (
        source_records, input_records, derived_records
    )):
        raise SystemExit("freeze manifest has invalid file groups")
    expected_sources = {
        item.relative_to(ROOT).as_posix() for item in source_paths(ROOT)
    }
    if set(source_records) != expected_sources:
        raise SystemExit("frozen public-source file set changed")
    if set(input_records) != set(CELLS):
        raise SystemExit("freeze manifest must contain one input per cell")
    if len(derived_records) != len(CELLS) * len(FOLDS):
        raise SystemExit("freeze manifest must contain 20 fold/cell scalers")
    expected_derived = {
        item.relative_to(ROOT).as_posix()
        for item in expected_scaler_paths(ROOT, "win1m")
    }
    if set(derived_records) != expected_derived:
        raise SystemExit("frozen fold/cell scaler set changed")
    for cell in CELLS:
        prefix = f"data/processed/input_scalers/{cell}_{payload.get('variant')}_"
        if sum(key.startswith(prefix) for key in derived_records) != len(FOLDS):
            raise SystemExit(f"freeze manifest must contain five scalers for {cell}")
        expected = f"data/processed/joint_v8_{cell}_win1m.h5"
        record = input_records[cell]
        if not isinstance(record, dict) or record.get("path") != expected:
            raise SystemExit(f"unexpected frozen input path for {cell}")
    for group in ("source_files", "derived_files"):
        for key, record in payload[group].items():
            if not isinstance(record, dict) or not {"path", "sha256"} <= set(record):
                raise SystemExit(f"invalid record in freeze group {group}")
            relative = Path(record["path"])
            if relative.is_absolute() or ".." in relative.parts or record["path"] != key:
                raise SystemExit(f"unsafe or mismatched path in freeze group {group}")
            frozen_path = ROOT / record["path"]
            if not frozen_path.is_file() or sha256(frozen_path) != record["sha256"]:
                raise SystemExit(f"frozen file changed: {record['path']}")
    for record in input_records.values():
        if not isinstance(record, dict) or not {
            "path", "size_bytes", "mtime_ns", "sha256"
        } <= set(record):
            raise SystemExit("invalid input record in freeze manifest")
        frozen_path = ROOT / record["path"]
        if not frozen_path.is_file():
            raise SystemExit(f"frozen input missing: {record['path']}")
        stat = frozen_path.stat()
        if int(stat.st_size) != record["size_bytes"] or int(stat.st_mtime_ns) != record["mtime_ns"]:
            raise SystemExit(f"frozen input identity changed: {record['path']}")
        if verify_input_hashes and sha256(frozen_path) != record["sha256"]:
            raise SystemExit(f"frozen input content changed: {record['path']}")
    return stored


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=sorted(FOLDS))
    parser.add_argument("--cell", choices=CELLS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--max-jobs", type=positive_int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, default=FREEZE)
    args = parser.parse_args()

    freeze_path = (
        args.freeze_manifest
        if args.freeze_manifest.is_absolute()
        else ROOT / args.freeze_manifest
    )
    freeze_digest = verify_freeze(freeze_path)
    os.environ["EPIINSULA_FREEZE_SHA256"] = freeze_digest

    if refresh_manifest([]) != 0:
        raise SystemExit("manifest contains invalid existing outputs; refusing overwrite")
    with MANIFEST.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    selected = []
    for row in rows:
        if row["status"] == "done":
            continue
        if row["status"] != "pending":
            raise SystemExit(f"unsafe manifest state: {row}")
        if args.fold is not None and int(row["fold"]) != args.fold:
            continue
        if args.cell is not None and row["cell"] != args.cell:
            continue
        if args.seed is not None and int(row["seed"]) != args.seed:
            continue
        selected.append(row)
    if args.max_jobs is not None:
        selected = selected[: args.max_jobs]
    emit({"event": "queue_selected", "n_jobs": len(selected), "dry_run": args.dry_run,
          "freeze_manifest_sha256": freeze_digest})
    if args.dry_run:
        for row in selected:
            print(row["command"])
        return 0

    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["EPIINSULA_REQUIRE_FROZEN_SCALERS"] = "1"
    for row in selected:
        # Recheck code and cheap input stat identity before every expensive job.
        verify_freeze(freeze_path, verify_input_hashes=False)
        job_name = f"{row['job_id']}_f{row['fold']}_{row['cell']}_s{row['seed']}"
        log_path = LOG_DIR / f"{job_name}.log"
        emit({"event": "job_start", "job": job_name, "command": row["command"]})
        with log_path.open("a", encoding="utf-8") as log:
            process = subprocess.run(
                shlex.split(row["command"]),
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        split = FOLDS[int(row["fold"])]
        # A successful process is not sufficient: verify the freeze again and
        # validate all result artifacts against this exact job contract.
        verify_freeze(freeze_path, verify_input_hashes=False)
        status = expected_status(
            ROOT / row["out_dir"],
            split,
            fold=int(row["fold"]),
            cell=row["cell"],
            seed=int(row["seed"]),
        )
        emit({
            "event": "job_end",
            "job": job_name,
            "returncode": process.returncode,
            "verified_status": status,
            "log": str(log_path.relative_to(ROOT)),
        })
        if process.returncode != 0 or status != "done":
            emit({"event": "queue_abort", "job": job_name})
            return 1
        refresh_manifest([])
    verify_freeze(freeze_path)
    emit({"event": "queue_complete", "n_jobs": len(selected)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
