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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(ROOT / "configs" / "strict_loco" / "manifest.json"))
    parser.add_argument("--out-dir", default=str(ROOT / "configs" / "strict_loco_moment_align"))
    parser.add_argument("--tag", default="moment_align")
    parser.add_argument("--loss-weight", type=float, default=0.02)
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_manifest = deepcopy(manifest)
    new_manifest["benchmark"]["id"] = f"phase1_strict_loco_seqrc_{args.tag}"
    new_manifest["benchmark"]["domain_generalization"] = "pooled_feature_mean_variance_alignment"
    new_manifest["benchmark"]["moment_loss_weight"] = float(args.loss_weight)
    new_manifest["folds"] = []
    for fold in manifest["folds"]:
        phase_path = Path(fold["phase_config"])
        phase = load_yaml(phase_path)
        heldout = fold["heldout"]
        suffix = phase["experiment"]["id"].removeprefix("phase1_strict_loco_seqrc_")
        phase["experiment"]["id"] = f"phase1_strict_loco_seqrc_{args.tag}_{suffix}"
        phase.setdefault("training", {})
        phase["training"]["domain_moment_alignment"] = {
            "enabled": True,
            "loss_weight": float(args.loss_weight),
            "warmup_epochs": 3,
            "align_variance": True,
        }
        phase["paths"]["run_dir"] = f"results/logs/{phase['experiment']['id']}"
        phase["paths"]["weight_dir"] = f"weights/phase1/strict_loco_{args.tag}/{suffix}"
        phase["paths"]["config_record"] = f"weights/phase1/strict_loco_{args.tag}/{suffix}/config.json"
        out_phase = out_dir / f"{phase['experiment']['id']}.yaml"
        out_phase.write_text(yaml.safe_dump(phase, sort_keys=False, allow_unicode=True), encoding="utf-8")
        item = deepcopy(fold)
        item["phase_config"] = str(out_phase)
        new_manifest["folds"].append(item)
        log_progress(f"strict LOCO moment_align config prepared heldout={heldout} phase={out_phase}")
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(new_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(new_manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
