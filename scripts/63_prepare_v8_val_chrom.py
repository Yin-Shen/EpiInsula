#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.verify_processed import verify_processed_dict
from src.utils.config import chromosome_order, load_config
from src.utils.merge import deep_merge, load_yaml
from src.utils.progress import log_progress


def safe_name(value: str) -> str:
    return value.replace("-", "").replace("_", "").lower()


def load_prepare_module():
    path = ROOT / "scripts" / "60_prepare_v8_singlecell.py"
    spec = importlib.util.spec_from_file_location("prepare_v8_singlecell", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--template-manifest", default=str(ROOT / "configs" / "v8_singlecell" / "posfull" / "manifest.json"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--weight-subdir", required=True)
    parser.add_argument("--cells", nargs="+", required=True)
    parser.add_argument("--val-chrom", required=True)
    args = parser.parse_args()
    base = load_config(args.config)
    template = json.loads(Path(args.template_manifest).read_text(encoding="utf-8"))
    folds = {fold["source"]: fold for fold in template["folds"]}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prepare = load_prepare_module()
    manifest = {
        "benchmark": {
            "id": args.id,
            "source_h5": template["benchmark"]["source_h5"],
            "source_stats": template["benchmark"]["source_stats"],
            "source_cell_lines": list(args.cells),
            "val_chroms": [args.val_chrom],
            "test_chroms": list(template["benchmark"]["test_chroms"]),
            "model": template["benchmark"]["model"],
            "training": template["benchmark"]["training"],
            "hypothesis": f"Use {args.val_chrom} for validation and return chr8 to training to test whether validation chromosome choice limits weak-cell performance.",
            "go_signal": "Cell test_id Pearson improves by at least 0.02 over current best.",
            "kill_signal": "Cell test_id Pearson fails to improve over current best.",
        },
        "folds": [],
    }
    chroms = chromosome_order(base["genome"]["chromosomes"])
    test_chroms = list(template["benchmark"]["test_chroms"])
    for cell in args.cells:
        source = load_yaml(folds[cell]["phase_config"])
        suffix = safe_name(cell)
        source["experiment"]["id"] = f"{args.id}_{suffix}"
        source["splits"]["val_chroms"] = [args.val_chrom]
        source["splits"]["train_chroms"] = [chrom for chrom in chroms if chrom not in set(test_chroms) | {args.val_chrom}]
        source["paths"]["split_index"] = f"data/processed/splits/{args.id}/{args.id}_{suffix}_split.npz"
        source["paths"]["run_dir"] = f"results/logs/{args.id}_{suffix}"
        source["paths"]["weight_dir"] = f"weights/v8/{args.weight_subdir}/{suffix}"
        source["paths"]["config_record"] = f"weights/v8/{args.weight_subdir}/{suffix}/config.json"
        out_phase = out_dir / f"{args.id}_{suffix}.yaml"
        out_phase.write_text(yaml.safe_dump(source, sort_keys=False, allow_unicode=True), encoding="utf-8")
        cfg = deep_merge(base, source)
        counts = prepare.make_split_index(cfg)
        result = verify_processed_dict(cfg)
        if result["status"] != "PASS":
            print(json.dumps(result["issues"], indent=2, ensure_ascii=False))
            return 1
        manifest["folds"].append({"source": cell, "phase_config": str(out_phase), "counts": counts, "val_chroms": [args.val_chrom]})
        log_progress(f"v8 val chrom config prepared id={args.id} source={cell} val={args.val_chrom} counts={counts}")
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
