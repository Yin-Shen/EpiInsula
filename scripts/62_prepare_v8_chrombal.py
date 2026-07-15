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

from src.utils.merge import load_yaml
from src.utils.progress import log_progress


def safe_name(value: str) -> str:
    return value.replace("-", "").replace("_", "").lower()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(ROOT / "configs" / "v8_singlecell" / "posfull" / "manifest.json"))
    parser.add_argument("--out-dir", default=str(ROOT / "configs" / "v8_singlecell" / "chrombal_all"))
    args = parser.parse_args()
    source_manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = deepcopy(source_manifest)
    manifest["benchmark"]["id"] = "v8_singlecell_chrombal_all"
    manifest["benchmark"]["hypothesis"] = "Per-chromosome sampling and grouped loss reduce dominance by large chromosomes and improve held-out small chromosome performance."
    manifest["benchmark"]["go_signal"] = "Any weak cell improves by at least 0.02 without another evaluated weak cell losing more than 0.01."
    manifest["benchmark"]["kill_signal"] = "Two consecutive cells fail to improve over posfull."
    manifest["folds"] = []
    for fold in source_manifest["folds"]:
        source = fold["source"]
        suffix = safe_name(source)
        phase = load_yaml(fold["phase_config"])
        phase["experiment"]["id"] = f"v8_singlecell_chrombal_{suffix}"
        phase["training"]["chrom_balanced_loss"] = {"enabled": True, "huber": True, "pearson": True}
        phase["sampling"] = {"default_mode": "per_chrom"}
        phase["paths"]["run_dir"] = f"results/logs/{phase['experiment']['id']}"
        phase["paths"]["weight_dir"] = f"weights/v8/singlecell_chrombal/{suffix}"
        phase["paths"]["config_record"] = f"weights/v8/singlecell_chrombal/{suffix}/config.json"
        out_phase = out_dir / f"{phase['experiment']['id']}.yaml"
        out_phase.write_text(yaml.safe_dump(phase, sort_keys=False, allow_unicode=True), encoding="utf-8")
        item = deepcopy(fold)
        item["phase_config"] = str(out_phase)
        manifest["folds"].append(item)
        log_progress(f"v8 chrombal config prepared source={source} phase={out_phase}")
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
