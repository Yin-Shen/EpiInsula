from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from epiinsula.split_index import effective_split_ids, expected_split_name
from epiinsula.config import input_channel_count, input_channel_names, load_config, project_root, resolve_path
from epiinsula.progress import log_progress


def invert_map(mapping: dict[str, int]) -> dict[int, str]:
    return {int(v): k for k, v in mapping.items()}


def split_name_map(cfg: dict[str, Any]) -> dict[int, str]:
    return {int(v): k for k, v in cfg["split_ids"].items()}


def expected_split(cell: str, chrom: str, cfg: dict[str, Any]) -> str | None:
    return expected_split_name(cell, chrom, cfg)


def finite_dataset(ds: h5py.Dataset, block: int = 8192) -> bool:
    n = int(ds.shape[0])
    for start in range(0, n, block):
        arr = ds[start : min(start + block, n)]
        if not np.isfinite(arr).all():
            return False
    return True


def h5_channel_indices(cfg: dict[str, Any], n_channels: int) -> list[int]:
    values = cfg.get("data", {}).get("h5_channel_indices")
    if values is None:
        return list(range(n_channels))
    idx = [int(value) for value in values]
    if not idx:
        raise ValueError("data.h5_channel_indices is empty")
    if min(idx) < 0 or max(idx) >= n_channels:
        raise ValueError(f"data.h5_channel_indices out of range for {n_channels} channels: {idx}")
    return idx


def verify_processed(config_path: str | Path) -> dict[str, Any]:
    cfg = load_config(config_path)
    return verify_processed_dict(cfg)


def verify_processed_dict(cfg: dict[str, Any]) -> dict[str, Any]:
    root = project_root()
    h5_path = resolve_path(cfg["paths"]["joint_h5"], root)
    cell_map_path = resolve_path(cfg["paths"]["cell_line_map"], root)
    chrom_map_path = resolve_path(cfg["paths"]["chrom_map"], root)
    issues = []
    if not h5_path.exists():
        raise FileNotFoundError(h5_path)
    cell_map = json.loads(cell_map_path.read_text(encoding="utf-8"))
    chrom_map = json.loads(chrom_map_path.read_text(encoding="utf-8"))
    id_to_cell = invert_map(cell_map)
    id_to_chrom = invert_map(chrom_map)
    id_to_split = split_name_map(cfg)
    with h5py.File(h5_path, "r") as h5:
        required = ["X_fine", "X_coarse", "y", "cell_line_id", "chrom_id", "sample_pos", "valid_mask", "split_id"]
        for key in required:
            if key not in h5:
                issues.append({"error": "missing_dataset", "dataset": key})
        if issues:
            return finalize(cfg, h5_path, issues, {})
        n = int(h5["y"].shape[0])
        shapes = {key: list(h5[key].shape) for key in required}
        for key in required:
            if int(h5[key].shape[0]) != n:
                issues.append({"error": "row_count_mismatch", "dataset": key, "n": int(h5[key].shape[0]), "expected": n})
        expected_channels = input_channel_count(cfg)
        channel_idx = h5_channel_indices(cfg, int(h5["X_fine"].shape[1]))
        if int(h5["X_coarse"].shape[1]) <= max(channel_idx):
            issues.append({"error": "coarse_channel_index_out_of_range", "got": int(h5["X_coarse"].shape[1]), "index": max(channel_idx)})
        if len(channel_idx) != expected_channels:
            issues.append({"error": "selected_channel_count_mismatch", "got": len(channel_idx), "expected": expected_channels})
        if "input_channel_order" in h5.attrs:
            got_channels = json.loads(h5.attrs["input_channel_order"])
            selected_channels = [got_channels[i] for i in channel_idx]
            if selected_channels != input_channel_names(cfg):
                issues.append({"error": "input_channel_order_mismatch", "got": selected_channels, "expected": input_channel_names(cfg)})
        for key in ["X_fine", "X_coarse", "y"]:
            if not finite_dataset(h5[key]):
                issues.append({"error": "non_finite", "dataset": key})
        valid = h5["valid_mask"][:]
        if valid.dtype != np.bool_:
            issues.append({"error": "valid_mask_not_bool", "dtype": str(valid.dtype)})
        if not bool(valid.all()):
            issues.append({"error": "invalid_samples_present", "count": int((~valid).sum())})
        cell_ids = h5["cell_line_id"][:].astype(np.int16)
        chrom_ids = h5["chrom_id"][:].astype(np.int16)
        split_ids = effective_split_ids(h5, cfg)
        pos = h5["sample_pos"][:].astype(np.int64)
        y = h5["y"][:].astype(np.float64)
        if y.size == 0:
            issues.append({"error": "empty_y"})
        else:
            if float(np.std(y)) <= 1e-8:
                issues.append({"error": "constant_y", "std": float(np.std(y))})
            q = np.quantile(y, [0.01, 0.5, 0.99])
            if np.allclose(q, 0.0):
                issues.append({"error": "all_zero_y_quantiles", "quantiles": q.tolist()})
        for cid in np.unique(cell_ids):
            if int(cid) not in id_to_cell:
                issues.append({"error": "unknown_cell_line_id", "id": int(cid)})
        for chid in np.unique(chrom_ids):
            if int(chid) not in id_to_chrom:
                issues.append({"error": "unknown_chrom_id", "id": int(chid)})
        for sid in np.unique(split_ids):
            if int(sid) not in id_to_split:
                issues.append({"error": "unknown_split_id", "id": int(sid)})
        counts = defaultdict(int)
        mismatch_examples = []
        for cid, chid, sid in zip(cell_ids, chrom_ids, split_ids):
            cell = id_to_cell.get(int(cid), f"unknown_{cid}")
            chrom = id_to_chrom.get(int(chid), f"unknown_{chid}")
            got = id_to_split.get(int(sid), f"unknown_{sid}")
            exp = expected_split(cell, chrom, cfg)
            counts[f"{cell}|{chrom}|{got}"] += 1
            if exp != got and len(mismatch_examples) < 20:
                mismatch_examples.append({"cell": cell, "chrom": chrom, "expected": exp, "got": got})
        if mismatch_examples:
            issues.append({"error": "split_assignment_mismatch", "examples": mismatch_examples})
        dtype = np.dtype([("cell", np.int16), ("chrom", np.int16), ("pos", np.int64)])
        keys = np.empty(n, dtype=dtype)
        keys["cell"] = cell_ids
        keys["chrom"] = chrom_ids
        keys["pos"] = pos
        unique_n = int(np.unique(keys).shape[0])
        if unique_n != n:
            issues.append({"error": "duplicate_samples", "n": n, "unique": unique_n})
        split_sets = {}
        for sid, name in id_to_split.items():
            mask = split_ids == sid
            split_sets[name] = set(map(tuple, keys[mask].tolist()))
        pairs = [("train", "val"), ("train", "test_id"), ("train", "test_loco"), ("val", "test_id"), ("val", "test_loco"), ("test_id", "test_loco")]
        leaks = []
        for a, b in pairs:
            overlap = len(split_sets.get(a, set()) & split_sets.get(b, set()))
            if overlap:
                leaks.append({"a": a, "b": b, "overlap": overlap})
        if leaks:
            issues.append({"error": "split_leakage", "overlaps": leaks})
        summary = {
            "n_samples": n,
            "shapes": shapes,
            "counts": dict(counts),
            "y_quantiles": np.quantile(y, [0.01, 0.05, 0.5, 0.95, 0.99]).tolist() if y.size else [],
            "y_mean": float(np.mean(y)) if y.size else None,
            "y_std": float(np.std(y)) if y.size else None,
        }
    return finalize(cfg, h5_path, issues, summary)


def finalize(cfg: dict[str, Any], h5_path: Path, issues: list[dict[str, Any]], summary: dict[str, Any]) -> dict[str, Any]:
    root = project_root()
    out = {
        "status": "PASS" if not issues else "FAIL",
        "h5_path": h5_path.relative_to(root).as_posix(),
        "n_issues": len(issues),
        "issues": issues,
        "summary": summary,
    }
    path = root / "results/logs" / f"{h5_path.stem}_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    if not issues:
        log_progress(
            f"Step 1 verify completed h5={h5_path.relative_to(root).as_posix()}"
        )
    else:
        log_progress(f"Step 1 verify failed n_issues={len(issues)}")
    return out
