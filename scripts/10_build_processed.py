#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.build_processed import build_processed
from src.utils.config import load_config
from src.utils.merge import deep_merge, load_yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--phase-config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.phase_config:
        cfg = deep_merge(cfg, load_yaml(args.phase_config))
        cfg["_config_path"] = f"{Path(args.config).resolve()} + {Path(args.phase_config).resolve()}"
    result = build_processed(cfg)
    stats = json.loads(result.stats_path.read_text(encoding="utf-8"))
    print(json.dumps({"h5": str(result.h5_path), "n_samples": result.n_samples, "by_split": stats["by_split"]}, ensure_ascii=False, indent=2))
    for row in stats["by_cell_chrom"]:
        print(
            f"{row['cell_line']}\t{row['chrom']}\t{row['split']}\t{row['n_valid']}\t{row['valid_rate']:.4f}\t"
            f"{row.get('y_mean', 0.0):.6f}\t{row.get('y_std', 0.0):.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
