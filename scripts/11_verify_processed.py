#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.verify_processed import verify_processed, verify_processed_dict
from src.utils.config import load_config
from src.utils.merge import deep_merge, load_yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--phase-config", default=None)
    args = parser.parse_args()
    config_arg = args.config
    if args.phase_config:
        cfg = deep_merge(load_config(args.config), load_yaml(args.phase_config))
        result = verify_processed_dict(cfg)
    else:
        result = verify_processed(config_arg)
    print(json.dumps({"status": result["status"], "n_issues": result["n_issues"], "h5": result["h5_path"]}, ensure_ascii=False, indent=2))
    if result["status"] != "PASS":
        print(json.dumps(result["issues"], ensure_ascii=False, indent=2))
        return 1
    summary = result["summary"]
    print(json.dumps({"n_samples": summary["n_samples"], "y_quantiles": summary["y_quantiles"], "y_std": summary["y_std"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
