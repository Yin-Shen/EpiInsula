#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.fold_scaler import fit_fold_scalers
from src.utils.config import load_config
from src.utils.merge import deep_merge, load_yaml
from src.utils.progress import log_progress


def safe_name(value: str) -> str:
    return value.replace("-", "").replace("_", "").lower()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--manifest", default=str(ROOT / "configs" / "singlecell" / "manifest.json"))
    parser.add_argument("--out-dir", default=str(ROOT / "configs" / "singlecell_rescale"))
    parser.add_argument("--id", default="phase1_singlecell_seqrc_rescale")
    parser.add_argument("--weight-subdir", default="singlecell_rescale")
    parser.add_argument("--scaler-root", default="data/processed/scalers/singlecell_h5balanced")
    args = parser.parse_args()
    base = load_config(args.config)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_manifest = deepcopy(manifest)
    new_manifest["benchmark"]["id"] = args.id
    new_manifest["benchmark"]["normalization"] = "source_cell_train_window_hdf5_scaler"
    new_manifest["folds"] = []
    for fold in manifest["folds"]:
        source = fold["source"]
        suffix = safe_name(source)
        phase = load_yaml(fold["phase_config"])
        phase["experiment"]["id"] = f"{args.id}_{suffix}"
        phase["paths"]["run_dir"] = f"results/logs/{phase['experiment']['id']}"
        phase["paths"]["weight_dir"] = f"weights/phase1/{args.weight_subdir}/{suffix}"
        phase["paths"]["config_record"] = f"weights/phase1/{args.weight_subdir}/{suffix}/config.json"
        phase["preprocessing"] = {
            "fold_rescale": {
                "enabled": True,
                "source_scaler_dir": "data/processed/scalers/phase1",
                "fold_scaler_dir": f"{args.scaler_root}/{suffix}",
                "sample_method": "hdf5_train_window_balanced",
            }
        }
        cfg = deep_merge(base, phase)
        fit_fold_scalers(cfg)
        out_phase = out_dir / f"{phase['experiment']['id']}.yaml"
        out_phase.write_text(yaml.safe_dump(phase, sort_keys=False, allow_unicode=True), encoding="utf-8")
        item = deepcopy(fold)
        item["phase_config"] = str(out_phase)
        new_manifest["folds"].append(item)
        log_progress(f"singlecell_rescale config prepared source={source} phase={out_phase}")
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(new_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(new_manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
