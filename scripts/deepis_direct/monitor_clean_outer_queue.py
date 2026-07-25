#!/usr/bin/env python3
"""Monitor the clean outer queue and enforce analysis ordering unattended."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
MANIFEST = ROOT / "results/deepis_direct/clean_outer_cv/job_manifest.tsv"
LOG = ROOT / "logs/clean_outer_cv/monitor.jsonl"
PREFLIGHT = ROOT / "scripts/deepis_direct/verify_clean_outer_artifacts.py"
ANALYZER = ROOT / "scripts/deepis_direct/analyze_clean_outer_oof.py"
EXPECTED = 60


def emit(event: str, **payload) -> None:
    record = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **payload,
    }
    line = json.dumps(record, sort_keys=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def status_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != EXPECTED:
        raise RuntimeError(f"job manifest has {len(rows)} rows, expected {EXPECTED}")
    for row in rows:
        status = row["status"]
        counts[status] = counts.get(status, 0) + 1
    return counts


def run_checked(label: str, command: list[str]) -> subprocess.CompletedProcess[str]:
    emit("command_start", label=label, command=command)
    process = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONPATH": "."},
    )
    emit(
        "command_end",
        label=label,
        returncode=process.returncode,
        output=process.stdout[-12000:],
    )
    return process


def queue_alive() -> bool:
    result = subprocess.run(
        ["pgrep", "-f", "scripts/deepis_direct/run_clean_outer_queue.py"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        raise SystemExit("--poll-seconds must be positive")

    last_done = -1
    last_change = time.monotonic()
    warned_stall = False
    emit("monitor_start", poll_seconds=args.poll_seconds, once=args.once)
    while True:
        counts = status_counts()
        done = counts.get("done", 0)
        pending = counts.get("pending", 0)
        invalid = EXPECTED - done - pending
        if invalid:
            emit("unsafe_manifest_status", counts=counts)
            return 1

        if done != last_done:
            emit("progress", done=done, pending=pending, counts=counts)
            last_done = done
            last_change = time.monotonic()
            warned_stall = False
            if done < EXPECTED:
                audit = run_checked(
                    "partial_preflight",
                    [sys.executable, str(PREFLIGHT), "--completed-only"],
                )
                if audit.returncode != 0:
                    emit("partial_preflight_failed", done=done)
                    return 1

        if done == EXPECTED:
            gate = run_checked(
                "final_deep_preflight",
                [sys.executable, str(PREFLIGHT), "--deep-h5-hash"],
            )
            if gate.returncode != 0:
                emit("final_preflight_failed")
                return 1
            analysis = run_checked(
                "frozen_analysis",
                [sys.executable, str(ANALYZER)],
            )
            if analysis.returncode != 0:
                emit("frozen_analysis_failed")
                return 1
            emit("monitor_complete", done=done)
            return 0

        if not queue_alive():
            emit("queue_not_running", done=done, pending=pending)
            return 1
        if time.monotonic() - last_change > 5400 and not warned_stall:
            emit("progress_stall_warning", done=done, pending=pending, seconds=5400)
            warned_stall = True
        if args.once:
            emit("monitor_once_complete", done=done, pending=pending)
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
