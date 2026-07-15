#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.motif import append_motif_features
from src.utils.config import load_config
from src.utils.merge import deep_merge, load_yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--phase-config", required=True)
    parser.add_argument("--source-h5", required=True)
    parser.add_argument("--output-h5", required=True)
    args = parser.parse_args()
    cfg = deep_merge(load_config(args.config), load_yaml(args.phase_config))
    output = append_motif_features(cfg, args.source_h5, args.output_h5)
    print(json.dumps({"output": str(output)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
