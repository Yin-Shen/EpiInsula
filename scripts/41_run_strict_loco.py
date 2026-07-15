#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], env: dict[str, str]) -> None:
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--manifest", default=str(ROOT / "configs" / "strict_loco" / "manifest.json"))
    parser.add_argument("--only-missing", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    env = os.environ.copy()
    for fold in manifest["folds"]:
        phase_config = fold["phase_config"]
        exp_id = Path(phase_config).stem
        metrics_path = ROOT / "results" / f"{exp_id}_metrics.json"
        if args.only_missing and metrics_path.exists():
            continue
        run([sys.executable, str(ROOT / "scripts" / "20_train_baseline.py"), "--config", args.config, "--phase-config", phase_config], env)
        run([sys.executable, str(ROOT / "scripts" / "30_eval_baseline.py"), "--config", args.config, "--phase-config", phase_config], env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
