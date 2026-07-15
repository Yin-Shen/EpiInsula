#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.verify_processed import verify_processed_dict
from src.train.trainer import run_training
from src.utils.config import load_config
from src.utils.merge import deep_merge, load_yaml
from src.utils.progress import log_progress


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--phase-config", default=str(ROOT / "configs" / "phase1_baseline.yaml"))
    args = parser.parse_args()
    cfg = deep_merge(load_config(args.config), load_yaml(args.phase_config))
    cfg["_config_path"] = f"{Path(args.config).resolve()} + {Path(args.phase_config).resolve()}"
    sanity = subprocess.run([sys.executable, str(ROOT / "scripts" / "00_sanity_check.py"), "--config", args.config], cwd=str(ROOT))
    if sanity.returncode != 0:
        log_progress("Step 2 training blocked sanity_failed")
        return sanity.returncode
    verify = verify_processed_dict(cfg)
    if verify["status"] != "PASS":
        log_progress("Step 2 training blocked processed_verify_failed")
        print(json.dumps(verify["issues"], ensure_ascii=False, indent=2))
        return 1
    result = run_training(cfg)
    print(json.dumps({"best_val_pearson": result.best_val_pearson, "best_epoch": result.best_epoch, "best_path": str(result.best_path), "last_path": str(result.last_path)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
