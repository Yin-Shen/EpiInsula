#!/usr/bin/env python3
"""Resumable sequential CPU runner for the frozen clean baseline manifest."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from scripts.deepis_direct.make_clean_baseline_manifest import (
    OUT,
    expected_status,
    main as refresh_manifest,
)
from scripts.deepis_direct.make_clean_outer_manifest import FOLDS


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
FREEZE = ROOT / "results/deepis_direct/clean_outer_baselines/freeze_manifest.json"
LOG_DIR = ROOT / "logs/clean_outer_baselines"
VERIFIER = ROOT / "scripts/deepis_direct/verify_clean_baseline_artifacts.py"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_verify_freeze() -> str:
    if not FREEZE.exists():
        raise SystemExit(f"missing baseline freeze manifest: {FREEZE}")
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    stored = payload.get("manifest_sha256")
    body = {key: value for key, value in payload.items() if key != "manifest_sha256"}
    observed = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if stored != observed:
        raise SystemExit("baseline freeze manifest digest mismatch")
    for relative, record in payload["source_files"].items():
        path = ROOT / relative
        if not path.exists() or file_sha256(path) != record["sha256"]:
            raise SystemExit(f"baseline source drift: {relative}")
    for relative, record in payload["input_files"].items():
        path = ROOT / relative
        if not path.exists():
            raise SystemExit(f"missing baseline input: {relative}")
        stat = path.stat()
        if stat.st_size != record["size_bytes"] or stat.st_mtime_ns != record["mtime_ns"]:
            raise SystemExit(f"baseline HDF5 identity drift: {relative}")
    return stored


def emit(payload: dict) -> None:
    print(json.dumps({
        **payload,
        "time_utc": datetime.now(timezone.utc).isoformat(),
    }, sort_keys=True), flush=True)


def main() -> int:
    freeze_digest = load_and_verify_freeze()
    if refresh_manifest() != 0:
        raise SystemExit("baseline manifest contains invalid existing outputs")
    with OUT.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONPATH": ".",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
    }
    for row in rows:
        if row["status"] == "done":
            continue
        if row["status"] != "pending":
            raise SystemExit(f"unsafe baseline manifest state: {row}")
        fold = int(row["fold"])
        cell = row["cell"]
        split = FOLDS[fold]
        out_dir = ROOT / row["out_dir"]
        job = f"{row['job_id']}_f{fold}_{cell}"
        log_path = LOG_DIR / f"{job}.log"
        command = shlex.split(row["command"])
        emit({"event": "job_start", "job": job, "command": command,
              "freeze_manifest_sha256": freeze_digest})
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            if process.returncode == 0:
                summary = out_dir / f"{cell}.json"
                verify = subprocess.run(
                    [sys.executable, str(VERIFIER), str(summary)],
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            else:
                verify = None
        status = expected_status(out_dir, cell, split)
        emit({
            "event": "job_end",
            "job": job,
            "log": str(log_path.relative_to(ROOT)),
            "train_returncode": process.returncode,
            "verify_returncode": None if verify is None else verify.returncode,
            "verified_status": status,
        })
        if process.returncode != 0 or verify is None or verify.returncode != 0 or status != "done":
            return 1
        if refresh_manifest() != 0:
            return 1
    emit({"event": "queue_complete", "jobs": len(rows)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
