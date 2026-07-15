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
from src.utils.progress import log_progress


def safe_name(value: str) -> str:
    return value.replace("-", "").replace("_", "").lower()


def strict_base_phase(base: dict[str, Any], benchmark: dict[str, Any], heldout: str) -> dict[str, Any]:
    chroms = chromosome_order(base["genome"]["chromosomes"])
    val_chroms = list(benchmark["val_chroms"])
    test_chroms = list(benchmark["test_chroms"])
    excluded = set(val_chroms) | set(test_chroms)
    train_chroms = [chrom for chrom in chroms if chrom not in excluded]
    exp_id = f"{benchmark['id']}_{safe_name(heldout)}"
    phase = {
        "experiment": {"id": exp_id},
        "sequence_features": {"enabled": True, "active": list(benchmark["sequence_features"])},
        "splits": {
            "train_chroms": train_chroms,
            "val_chroms": val_chroms,
            "test_chroms": test_chroms,
            "loco_test_chroms": test_chroms,
            "loco_holdout_cell_lines": [heldout],
            "id_train_cell_lines": [cell for cell in base["cell_lines"] if cell != heldout],
            "loco_train_cell_lines": [cell for cell in base["cell_lines"] if cell != heldout],
            "ignored_split_name": "ignored",
        },
        "split_ids": {"train": 0, "val": 1, "test_id": 2, "test_loco": 3, "ignored": 4},
        "model": deepcopy(benchmark["model"]),
        "training": deepcopy(benchmark["training"]),
        "paths": {
            "joint_h5": benchmark["source_h5"],
            "processed_stats": base["paths"]["processed_stats"],
            "split_index": f"{benchmark['split_dir']}/{exp_id}_split.npz",
            "run_dir": f"results/logs/{exp_id}",
            "weight_dir": f"weights/phase1/strict_loco/{safe_name(heldout)}",
            "config_record": f"weights/phase1/strict_loco/{safe_name(heldout)}/config.json",
        },
    }
    return phase


def merged_config(base: dict[str, Any], phase: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in phase.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key].update(value)
        else:
            out[key] = value
    return out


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--out-dir", default=str(ROOT / "configs" / "strict_loco"))
    args = parser.parse_args()
    base = load_config(args.config)
    benchmark = {
        "id": "phase1_strict_loco_seqrc",
        "source_h5": "data/processed/joint_v7_seq.h5",
        "split_dir": "data/processed/splits/phase1_strict_loco_seqrc",
        "heldout_cell_lines": list(base["cell_lines"].keys()),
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"benchmark": benchmark, "folds": []}
    for heldout in benchmark["heldout_cell_lines"]:
        phase = strict_base_phase(base, benchmark, heldout)
        cfg = merged_config(base, phase)
        phase_path = out_dir / f"{phase['experiment']['id']}.yaml"
        phase_path.write_text(yaml.safe_dump(phase, sort_keys=False, allow_unicode=True), encoding="utf-8")
        counts = make_split_index(cfg)
        result = verify_processed_dict(cfg)
        if result["status"] != "PASS":
            print(json.dumps(result["issues"], indent=2, ensure_ascii=False))
            return 1
        manifest["folds"].append({"heldout": heldout, "phase_config": str(phase_path), "counts": counts})
        log_progress(f"strict LOCO prepared heldout={heldout} counts={counts}")
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
