from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else project_root() / "configs" / "base.yaml"
    with cfg_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["_config_path"] = str(cfg_path.resolve())
    cfg["_project_root"] = str(project_root())
    return cfg


def resolve_path(value: str | Path, root: Path | None = None) -> Path:
    p = Path(os.path.expandvars(str(value))).expanduser()
    if p.is_absolute():
        return p
    return (root or project_root()) / p


def resolve_reference_fasta(cfg: dict[str, Any]) -> Path:
    env_name = cfg.get("reference", {}).get("env", "HG38_FA")
    value = os.environ.get(env_name, "").strip()
    if value:
        path = Path(value).expanduser()
        if path.exists():
            return path.resolve()
        raise FileNotFoundError(f"{env_name} points to missing FASTA: {path}")
    if sys.stdin.isatty():
        entered = input(f"Enter hg38.fa path for {env_name}: ").strip()
        if entered:
            path = Path(entered).expanduser()
            if path.exists():
                return path.resolve()
            raise FileNotFoundError(f"Entered FASTA path does not exist: {path}")
    raise RuntimeError(f"Missing hg38 FASTA. Set {env_name} or run interactively and enter the path.")


def chromosome_order(chroms: list[str]) -> list[str]:
    def key(chrom: str) -> tuple[int, int | str]:
        body = chrom.removeprefix("chr")
        if body.isdigit():
            return (0, int(body))
        return (1, body)

    return sorted(chroms, key=key)


def sequence_feature_names(cfg: dict[str, Any]) -> list[str]:
    item = cfg.get("sequence_features", {})
    if not bool(item.get("enabled", False)):
        return []
    return list(item.get("active", []))


def motif_feature_specs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    item = cfg.get("motif_features", {})
    if not bool(item.get("enabled", False)):
        return []
    return list(item.get("items", []))


def motif_feature_names(cfg: dict[str, Any]) -> list[str]:
    names = []
    for spec in motif_feature_specs(cfg):
        outputs = spec.get("outputs")
        if outputs:
            names.extend(list(outputs))
        else:
            name = str(spec["name"])
            names.extend([f"{name}_FWD", f"{name}_REV"])
    return names


def input_channel_names(cfg: dict[str, Any]) -> list[str]:
    return list(cfg["signals"]["active"]) + sequence_feature_names(cfg) + motif_feature_names(cfg)


def input_channel_count(cfg: dict[str, Any]) -> int:
    return len(input_channel_names(cfg))


def derived_channel_specs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    item = cfg.get("derived_channels", {})
    if not bool(item.get("enabled", False)):
        return []
    return list(item.get("items", []))


def model_input_channel_count(cfg: dict[str, Any]) -> int:
    return input_channel_count(cfg) + len(derived_channel_specs(cfg))
