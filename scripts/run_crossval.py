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
    FOLDS,
    OUT as MANIFEST,
    ROOT,
    expected_status,
    main as refresh_manifest,
)


LOG_DIR = ROOT / "logs/clean_outer_cv"
EVENTS = LOG_DIR / "events.jsonl"
FREEZE = ROOT / "source_data/freeze_manifest.json"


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


def verify_freeze() -> str:
    if not FREEZE.exists():
        raise SystemExit(f"missing freeze manifest: {FREEZE}")
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    stored = payload.get("manifest_sha256")
    base = {key: value for key, value in payload.items() if key != "manifest_sha256"}
    observed = hashlib.sha256(
        json.dumps(base, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if stored != observed:
        raise SystemExit("freeze manifest digest mismatch")
    for record in payload["source_files"].values():
        path = ROOT / record["path"]
        if sha256(path) != record["sha256"]:
            raise SystemExit(f"frozen source changed: {record['path']}")
    for record in payload["input_files"].values():
        path = ROOT / record["path"]
        stat = path.stat()
        if int(stat.st_size) != record["size_bytes"] or int(stat.st_mtime_ns) != record["mtime_ns"]:
            raise SystemExit(f"frozen input identity changed: {record['path']}")
    return stored


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=sorted(FOLDS))
    parser.add_argument("--cell")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    freeze_digest = verify_freeze()

    if refresh_manifest() != 0:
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
    for row in selected:
        # Recheck code and cheap input stat identity before every expensive job.
        verify_freeze()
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
        status = expected_status(ROOT / row["out_dir"], split)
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
        refresh_manifest()
    emit({"event": "queue_complete", "n_jobs": len(selected)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
