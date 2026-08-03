#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from epiinsula.verify_dataset import verify_processed, verify_processed_dict
from epiinsula.config import load_config
from epiinsula.merge import deep_merge, load_yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--phase-config", required=True)
    parser.add_argument("--variant", help="override the per-cell output paths, e.g. win1m")
    args = parser.parse_args()
    cfg = deep_merge(load_config(args.config), load_yaml(args.phase_config))
    if args.variant:
        stem = Path(args.phase_config).stem
        if not stem.startswith("inputs_"):
            raise SystemExit("cannot infer cell from --phase-config; expected inputs_<cell>.yaml")
        cell = stem.removeprefix("inputs_")
        paths = cfg["paths"]
        paths["joint_h5"] = f"data/processed/joint_v8_{cell}_{args.variant}.h5"
        paths["processed_stats"] = f"data/processed/joint_v8_{cell}_{args.variant}_stats.json"
        paths["cell_line_map"] = f"data/processed/cell_line_map_{cell}_{args.variant}.json"
        paths["chrom_map"] = f"data/processed/chrom_map_{cell}_{args.variant}.json"
        paths["processed"] = f"data/processed/{cell}_{args.variant}_work"
    result = verify_processed_dict(cfg)
    print(json.dumps({"status": result["status"], "n_issues": result["n_issues"], "h5": result["h5_path"]}, ensure_ascii=False, indent=2))
    if result["status"] != "PASS":
        print(json.dumps(result["issues"], ensure_ascii=False, indent=2))
        return 1
    summary = result["summary"]
    print(json.dumps({"n_samples": summary["n_samples"], "y_quantiles": summary["y_quantiles"], "y_std": summary["y_std"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
