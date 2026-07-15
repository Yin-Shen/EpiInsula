#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.merge import load_yaml
from src.utils.progress import log_progress


def safe_name(value: str) -> str:
    return value.replace("-", "").replace("_", "").lower()


def set_if_present(target: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        target[key] = value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(ROOT / "configs" / "singlecell" / "manifest.json"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--weight-subdir", required=True)
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument("--n-heads", type=int)
    parser.add_argument("--n-layers", type=int)
    parser.add_argument("--per-signal-channels", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--use-positional-encoding", action="store_true")
    parser.add_argument("--coarse-attention-mode", choices=["mean", "full"])
    parser.add_argument("--include-center-token", action="store_true")
    parser.add_argument("--max-position-tokens", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--huber-delta", type=float)
    parser.add_argument("--pearson-weight", type=float)
    parser.add_argument("--grad-clip-norm", type=float)
    parser.add_argument("--reverse-complement-prob", type=float)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_manifest = deepcopy(manifest)
    new_manifest["benchmark"]["id"] = args.id
    set_if_present(new_manifest["benchmark"]["model"], "hidden_dim", args.hidden_dim)
    set_if_present(new_manifest["benchmark"]["model"], "n_heads", args.n_heads)
    set_if_present(new_manifest["benchmark"]["model"], "n_layers", args.n_layers)
    set_if_present(new_manifest["benchmark"]["model"], "per_signal_channels", args.per_signal_channels)
    set_if_present(new_manifest["benchmark"]["model"], "dropout", args.dropout)
    if args.use_positional_encoding:
        new_manifest["benchmark"]["model"]["use_positional_encoding"] = True
    set_if_present(new_manifest["benchmark"]["model"], "coarse_attention_mode", args.coarse_attention_mode)
    if args.include_center_token:
        new_manifest["benchmark"]["model"]["include_center_token"] = True
    set_if_present(new_manifest["benchmark"]["model"], "max_position_tokens", args.max_position_tokens)
    set_if_present(new_manifest["benchmark"]["training"], "batch_size", args.batch_size)
    set_if_present(new_manifest["benchmark"]["training"], "lr", args.lr)
    set_if_present(new_manifest["benchmark"]["training"], "weight_decay", args.weight_decay)
    set_if_present(new_manifest["benchmark"]["training"], "max_epochs", args.max_epochs)
    set_if_present(new_manifest["benchmark"]["training"], "patience", args.patience)
    set_if_present(new_manifest["benchmark"]["training"], "huber_delta", args.huber_delta)
    set_if_present(new_manifest["benchmark"]["training"], "pearson_weight", args.pearson_weight)
    set_if_present(new_manifest["benchmark"]["training"], "grad_clip_norm", args.grad_clip_norm)
    set_if_present(new_manifest["benchmark"]["training"], "reverse_complement_prob", args.reverse_complement_prob)
    set_if_present(new_manifest["benchmark"]["training"], "seed", args.seed)
    new_manifest["folds"] = []
    for fold in manifest["folds"]:
        source = fold["source"]
        suffix = safe_name(source)
        phase = load_yaml(fold["phase_config"])
        phase["experiment"]["id"] = f"{args.id}_{suffix}"
        phase["model"] = deepcopy(new_manifest["benchmark"]["model"])
        phase["training"] = deepcopy(new_manifest["benchmark"]["training"])
        phase["paths"]["run_dir"] = f"results/logs/{phase['experiment']['id']}"
        phase["paths"]["weight_dir"] = f"weights/phase1/{args.weight_subdir}/{suffix}"
        phase["paths"]["config_record"] = f"weights/phase1/{args.weight_subdir}/{suffix}/config.json"
        out_phase = out_dir / f"{phase['experiment']['id']}.yaml"
        out_phase.write_text(yaml.safe_dump(phase, sort_keys=False, allow_unicode=True), encoding="utf-8")
        item = deepcopy(fold)
        item["phase_config"] = str(out_phase)
        new_manifest["folds"].append(item)
        log_progress(f"singlecell variant config prepared id={args.id} source={source} phase={out_phase}")
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(new_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(new_manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
