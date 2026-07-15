#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.evaluate import group_metrics, load_model, save_predictions
from src.eval.statistics import bootstrap_pearson_ci
from src.train.trainer import BatchCellNormalizer, augment_derived_channels, h5_channel_indices
from src.train.v6_dual_baseline import append_experiment_log
from src.utils.config import load_config, project_root, resolve_path
from src.utils.merge import deep_merge, load_yaml
from src.utils.progress import log_progress


def safe_name(value: str) -> str:
    return value.replace("-", "").replace("_", "").lower()


def load_maps(cfg: dict[str, Any]) -> tuple[dict[str, int], dict[int, str], dict[str, int], dict[int, str]]:
    root = project_root()
    cell_map = json.loads(resolve_path(cfg["paths"]["cell_line_map"], root).read_text(encoding="utf-8"))
    chrom_map = json.loads(resolve_path(cfg["paths"]["chrom_map"], root).read_text(encoding="utf-8"))
    id_to_cell = {int(v): k for k, v in cell_map.items()}
    id_to_chrom = {int(v): k for k, v in chrom_map.items()}
    return cell_map, id_to_cell, chrom_map, id_to_chrom


class CellChromDataset(Dataset):
    def __init__(self, h5_path: Path, cfg: dict[str, Any], target_cell: str, chroms: list[str]) -> None:
        cell_map, _, chrom_map, _ = load_maps(cfg)
        target_id = int(cell_map[target_cell])
        chrom_ids = {int(chrom_map[chrom]) for chrom in chroms}
        with h5py.File(h5_path, "r") as h5:
            valid = h5["valid_mask"][:].astype(bool)
            cells = h5["cell_line_id"][:].astype(np.int16)
            chrom_arr = h5["chrom_id"][:].astype(np.int16)
            idx = np.where((cells == target_id) & np.isin(chrom_arr, list(chrom_ids)) & valid)[0]
            if idx.size == 0:
                raise RuntimeError(f"empty transfer dataset for {target_cell}")
            channel_idx = h5_channel_indices(cfg, int(h5["X_fine"].shape[1]))
            self.fine = h5["X_fine"][idx].astype(np.float32)[:, channel_idx, :]
            self.coarse = h5["X_coarse"][idx].astype(np.float32)[:, channel_idx, :]
            self.y = h5["y"][idx].astype(np.float32)
            self.cell = h5["cell_line_id"][idx].astype(np.int64)
            self.chrom = h5["chrom_id"][idx].astype(np.int64)
            self.pos = h5["sample_pos"][idx].astype(np.int64)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.fine[idx]),
            torch.from_numpy(self.coarse[idx]),
            torch.tensor(self.cell[idx], dtype=torch.long),
            torch.tensor(self.y[idx], dtype=torch.float32),
            torch.tensor(self.chrom[idx], dtype=torch.long),
            torch.tensor(self.pos[idx], dtype=torch.long),
        )


def predict_cell_chroms(cfg: dict[str, Any], checkpoint: Path, target_cell: str, chroms: list[str], batch_size: int) -> dict[str, np.ndarray]:
    root = project_root()
    h5_path = resolve_path(cfg["paths"]["joint_h5"], root)
    ds = CellChromDataset(h5_path, cfg, target_cell, chroms)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(cfg["training"].get("amp", False)) and device.type == "cuda"
    model = load_model(cfg, checkpoint, device)
    batch_normalizer = BatchCellNormalizer(cfg, device)
    pred_parts = []
    y_parts = []
    cell_parts = []
    chrom_parts = []
    pos_parts = []
    with torch.no_grad():
        for fine, coarse, cell, y, chrom, pos in loader:
            fine = fine.to(device, non_blocking=True)
            coarse = coarse.to(device, non_blocking=True)
            clip_value = float(cfg["training"].get("input_clip_value", 0.0))
            if clip_value > 0.0:
                fine = fine.clamp(-clip_value, clip_value)
                coarse = coarse.clamp(-clip_value, clip_value)
            cell_device = cell.to(device, non_blocking=True)
            fine, coarse = batch_normalizer(fine, coarse, cell_device)
            fine, coarse = augment_derived_channels(fine, coarse, cfg)
            with autocast(device_type=device.type, enabled=amp_enabled):
                pred = model(fine, coarse, cell_device)
            pred_parts.append(pred.cpu().numpy())
            y_parts.append(y.numpy())
            cell_parts.append(cell.numpy())
            chrom_parts.append(chrom.numpy())
            pos_parts.append(pos.numpy())
    return {
        "pred": np.concatenate(pred_parts).astype(np.float32),
        "y": np.concatenate(y_parts).astype(np.float32),
        "cell_line_id": np.concatenate(cell_parts).astype(np.int16),
        "chrom_id": np.concatenate(chrom_parts).astype(np.int16),
        "sample_pos": np.concatenate(pos_parts).astype(np.int64),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--manifest", default=str(ROOT / "configs" / "singlecell" / "manifest.json"))
    parser.add_argument("--out", default=str(ROOT / "results" / "phase1_singlecell_transfer_matrix.json"))
    parser.add_argument("--predictions-dir")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    base = load_config(args.config)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    target_cells = list(manifest["benchmark"]["source_cell_lines"])
    test_chroms = list(manifest["benchmark"]["test_chroms"])
    matrix: dict[str, dict[str, Any]] = {}
    if args.predictions_dir:
        predictions_dir = Path(args.predictions_dir)
        if not predictions_dir.is_absolute():
            predictions_dir = ROOT / predictions_dir
    else:
        predictions_dir = ROOT / "results" / "predictions" / f"{manifest['benchmark']['id']}_transfer"
    folds_by_source = {item["source"]: item for item in manifest["folds"]}
    for source_cell, item in folds_by_source.items():
        cfg = deep_merge(base, load_yaml(item["phase_config"]))
        checkpoint = resolve_path(cfg["paths"]["weight_dir"], project_root()) / "best.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        _, id_to_cell, _, id_to_chrom = load_maps(cfg)
        source_key = safe_name(source_cell)
        matrix[source_cell] = {}
        for target_cell in target_cells:
            target_key = safe_name(target_cell)
            data = predict_cell_chroms(cfg, checkpoint, target_cell, test_chroms, int(args.batch_size))
            pred_path = predictions_dir / f"{source_key}_to_{target_key}.npz"
            save_predictions(pred_path, data)
            metrics = group_metrics(data, id_to_cell, id_to_chrom)
            ci = bootstrap_pearson_ci(data["pred"], data["y"], n_boot=1000, seed=42)
            metrics["bootstrap_pearson_ci_95"] = [float(ci[0]), float(ci[1])]
            metrics["prediction_path"] = str(pred_path)
            matrix[source_cell][target_cell] = metrics
            append_experiment_log(
                f"phase1_singlecell_transfer_{source_key}_to_{target_key}",
                cfg,
                int(cfg["training"]["seed"]),
                metrics["overall"]["pearson"] if source_cell == target_cell else None,
                metrics["overall"]["pearson"] if source_cell != target_cell else None,
                f"source={source_cell} target={target_cell} transfer_matrix_eval",
            )
            log_progress(f"singlecell transfer evaluated source={source_cell} target={target_cell} pearson={metrics['overall']['pearson']:.6f}")
    diagonal = [matrix[cell][cell]["overall"]["pearson"] for cell in target_cells]
    off_diag = [matrix[source][target]["overall"]["pearson"] for source in target_cells for target in target_cells if source != target]
    out = {
        "manifest": manifest,
        "test_chroms": test_chroms,
        "matrix": matrix,
        "summary": {
            "diagonal_mean": float(np.mean(diagonal)),
            "off_diagonal_mean": float(np.mean(off_diag)),
            "diagonal": {cell: float(matrix[cell][cell]["overall"]["pearson"]) for cell in target_cells},
            "best_transfer_to_target": {
                target: max((source for source in target_cells if source != target), key=lambda source: matrix[source][target]["overall"]["pearson"])
                for target in target_cells
            },
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    log_progress(f"singlecell transfer matrix completed out={out_path} diagonal_mean={out['summary']['diagonal_mean']:.6f} off_diagonal_mean={out['summary']['off_diagonal_mean']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
