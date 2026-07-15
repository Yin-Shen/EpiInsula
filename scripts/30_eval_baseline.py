#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.evaluate import evaluate_baseline
from src.utils.config import load_config
from src.utils.merge import deep_merge, load_yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--phase-config", default=str(ROOT / "configs" / "phase1_baseline.yaml"))
    args = parser.parse_args()
    cfg = deep_merge(load_config(args.config), load_yaml(args.phase_config))
    metrics = evaluate_baseline(cfg)
    print(
        json.dumps(
            {
                "test_id_pearson": metrics["test_id"]["overall"]["pearson"],
                "test_loco_pearson": metrics["test_loco"]["overall"]["pearson"],
                "test_loco_ci": metrics["test_loco"]["bootstrap_pearson_ci_95"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
