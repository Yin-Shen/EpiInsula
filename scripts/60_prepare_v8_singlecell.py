#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.split_index import expected_split_name
from src.data.verify_processed import verify_processed_dict
from src.utils.config import chromosome_order, load_config, project_root, resolve_path
from src.utils.merge import deep_merge
from src.utils.progress import log_progress


def safe_name(value: str) -> str:
    return value.replace("-", "").replace("_", "").lower()


def make_phase(base: dict[str, Any], benchmark: dict[str, Any], source_cell: str, val_chroms: list[str]) -> dict[str, Any]:
    chroms = chromosome_order(base["genome"]["chromosomes"])
    test_chroms = list(benchmark["test_chroms"])
    excluded = set(val_chroms) | set(test_chroms)
    train_chroms = [chrom for chrom in chroms if chrom not in excluded]
    suffix = safe_name(source_cell)
    exp_id = f"{benchmark['id']}_{suffix}"
    other_cells = [cell for cell in base["cell_lines"] if cell != source_cell]
    return {
        "experiment": {"id": exp_id},
        "sequence_features": {"enabled": True, "active": list(benchmark["sequence_features"])},
        "splits": {
            "train_chroms": train_chroms,
            "val_chroms": val_chroms,
            "test_chroms": test_chroms,
            "loco_test_chroms": test_chroms,
            "loco_holdout_cell_lines": other_cells,
            "id_train_cell_lines": [source_cell],
            "loco_train_cell_lines": [source_cell],
            "ignored_split_name": "ignored",
        },
        "split_ids": {"train": 0, "val": 1, "test_id": 2, "test_loco": 3, "ignored": 4},
        "model": deepcopy(benchmark["model"]),
        "training": deepcopy(benchmark["training"]),
        "paths": {
            "joint_h5": benchmark["source_h5"],
            "processed_stats": benchmark["source_stats"],
            "split_index": f"{benchmark['split_dir']}/{exp_id}_split.npz",
            "run_dir": f"results/logs/{exp_id}",
            "weight_dir": f"weights/v8/{benchmark['weight_subdir']}/{suffix}",
            "config_record": f"weights/v8/{benchmark['weight_subdir']}/{suffix}/config.json",
        },
    }


def make_split_index(cfg: dict[str, Any]) -> dict[str, int]:
    root = project_root()
    h5_path = resolve_path(cfg["paths"]["joint_h5"], root)
    split_path = resolve_path(cfg["paths"]["split_index"], root)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    cell_map = json.loads(resolve_path(cfg["paths"]["cell_line_map"], root).read_text(encoding="utf-8"))
    chrom_map = json.loads(resolve_path(cfg["paths"]["chrom_map"], root).read_text(encoding="utf-8"))
    id_to_cell = {int(v): k for k, v in cell_map.items()}
    id_to_chrom = {int(v): k for k, v in chrom_map.items()}
    name_to_split = {k: int(v) for k, v in cfg["split_ids"].items()}
    with h5py.File(h5_path, "r") as h5:
        cells = h5["cell_line_id"][:].astype(np.int16)
        chroms = h5["chrom_id"][:].astype(np.int16)
    split = np.full(cells.shape[0], name_to_split["ignored"], dtype=np.int8)
    counts = {name: 0 for name in name_to_split}
    for cid in np.unique(cells):
        cell = id_to_cell[int(cid)]
        cell_mask = cells == cid
        for chid in np.unique(chroms[cell_mask]):
            chrom = id_to_chrom[int(chid)]
            name = expected_split_name(cell, chrom, cfg)
            if name is None:
                name = "ignored"
            mask = cell_mask & (chroms == chid)
            split[mask] = name_to_split[name]
            counts[name] += int(mask.sum())
    np.savez_compressed(split_path, split_id=split)
    return counts


def write_benchmark(base: dict[str, Any], benchmark: dict[str, Any], out_dir: Path, val_override: dict[str, list[str]]) -> dict[str, Any]:
    manifest = {"benchmark": benchmark, "folds": []}
    out_dir.mkdir(parents=True, exist_ok=True)
    for source_cell in benchmark["source_cell_lines"]:
        val_chroms = val_override.get(source_cell, list(benchmark["val_chroms"]))
        phase = make_phase(base, benchmark, source_cell, val_chroms)
        cfg = deep_merge(base, phase)
        phase_path = out_dir / f"{phase['experiment']['id']}.yaml"
        phase_path.write_text(yaml.safe_dump(phase, sort_keys=False, allow_unicode=True), encoding="utf-8")
        counts = make_split_index(cfg)
        result = verify_processed_dict(cfg)
        if result["status"] != "PASS":
            print(json.dumps(result["issues"], indent=2, ensure_ascii=False))
            raise SystemExit(1)
        manifest["folds"].append({"source": source_cell, "phase_config": str(phase_path), "counts": counts, "val_chroms": val_chroms})
        log_progress(f"v8 config prepared id={benchmark['id']} source={source_cell} val={val_chroms} counts={counts}")
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--out-root", default=str(ROOT / "configs" / "v8_singlecell"))
    args = parser.parse_args()
    base = load_config(args.config)
    benchmark = {
        "id": "v8_singlecell_posfull",
        "source_h5": "data/processed/joint_v8_source_seq.h5",
        "source_stats": "data/processed/joint_v8_source_seq_stats.json",
        "split_dir": "data/processed/splits/v8_singlecell_posfull",
        "weight_subdir": "singlecell_posfull",
        "source_cell_lines": list(base["cell_lines"].keys()),
        "val_chroms": ["chr8"],
        "test_chroms": ["chr11", "chr16", "chr22"],
        "sequence_features": ["SEQ_A", "SEQ_C", "SEQ_G", "SEQ_T", "SEQ_CPG"],
        "model": {
            "architecture": "Phase1FiLMBaseline",
            "hidden_dim": 384,
            "n_heads": 6,
            "n_layers": 4,
            "dropout": 0.15,
            "per_signal_channels": 48,
            "cell_embedding_dim": 16,
            "use_cell_film": False,
            "use_positional_encoding": True,
            "coarse_attention_mode": "full",
            "include_center_token": True,
            "max_position_tokens": 512,
        },
        "training": {
            "seed": 42,
            "batch_size": 256,
            "lr": 0.0003,
            "weight_decay": 0.0001,
            "max_epochs": 60,
            "patience": 6,
            "huber_delta": 0.5,
            "pearson_weight": 0.5,
            "warmup_epochs": 2,
            "ema_decay": 0.999,
            "num_workers": 0,
            "pin_memory": True,
            "input_clip_value": 5.0,
            "amp": False,
            "grad_clip_norm": 0.5,
            "adam_eps": 0.000001,
            "adam_amsgrad": True,
            "reverse_complement_aug": True,
            "reverse_complement_prob": 0.5,
        },
    }
    out_root = Path(args.out_root)
    base_manifest = write_benchmark(base, benchmark, out_root / "posfull", {})
    val21 = deepcopy(benchmark)
    val21["id"] = "v8_singlecell_posfull_val21"
    val21["split_dir"] = "data/processed/splits/v8_singlecell_posfull_val21"
    val21["weight_subdir"] = "singlecell_posfull_val21"
    val21["source_cell_lines"] = ["K562"]
    val21_manifest = write_benchmark(base, val21, out_root / "posfull_val21", {"K562": ["chr21"]})
    summary = {"posfull": base_manifest, "posfull_val21": val21_manifest}
    summary_path = out_root / "manifest.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
