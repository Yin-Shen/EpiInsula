from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader

from src.eval.statistics import bootstrap_pearson_ci, regression_metrics
from src.models.baseline import Phase1FiLMBaseline
from src.train.trainer import BatchCellNormalizer, JointH5Dataset, augment_derived_channels
from src.train.v6_dual_baseline import append_experiment_log
from src.utils.config import model_input_channel_count, project_root, resolve_path
from src.utils.progress import log_progress


def load_maps(cfg: dict[str, Any]) -> tuple[dict[int, str], dict[int, str]]:
    root = project_root()
    cell_map = json.loads(resolve_path(cfg["paths"]["cell_line_map"], root).read_text(encoding="utf-8"))
    chrom_map = json.loads(resolve_path(cfg["paths"]["chrom_map"], root).read_text(encoding="utf-8"))
    return {int(v): k for k, v in cell_map.items()}, {int(v): k for k, v in chrom_map.items()}


def load_model(cfg: dict[str, Any], checkpoint_path: Path, device: torch.device) -> Phase1FiLMBaseline:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = Phase1FiLMBaseline(
        n_cell_lines=len(cfg["cell_lines"]),
        n_signals=model_input_channel_count(cfg),
        hidden=int(cfg["model"]["hidden_dim"]),
        dropout=float(cfg["model"]["dropout"]),
        n_heads=int(cfg["model"]["n_heads"]),
        n_layers=int(cfg["model"]["n_layers"]),
        per_signal_channels=int(cfg["model"]["per_signal_channels"]),
        cell_embedding_dim=int(cfg["model"]["cell_embedding_dim"]),
        use_cell_film=bool(cfg["model"].get("use_cell_film", True)),
        use_positional_encoding=bool(cfg["model"].get("use_positional_encoding", False)),
        coarse_attention_mode=str(cfg["model"].get("coarse_attention_mode", "mean")),
        include_center_token=bool(cfg["model"].get("include_center_token", False)),
        max_position_tokens=int(cfg["model"].get("max_position_tokens", 512)),
        use_dilated_conv=bool(cfg["model"].get("use_dilated_conv", False)),
        dilated_layers=int(cfg["model"].get("dilated_layers", 0)),
        dilated_kernel_size=int(cfg["model"].get("dilated_kernel_size", 5)),
        use_boundary_contrast=bool(cfg["model"].get("use_boundary_contrast", False)),
        use_anchor_delta=bool(cfg["model"].get("use_anchor_delta", False)),
        use_extrusion_bottleneck=bool(cfg["model"].get("use_extrusion_bottleneck", False)),
        use_dual_pathway=bool(cfg["model"].get("use_dual_pathway", False)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


def predict_split(cfg: dict[str, Any], checkpoint_path: Path, split: str, batch_size: int = 512) -> dict[str, np.ndarray]:
    root = project_root()
    h5_path = resolve_path(cfg["paths"]["joint_h5"], root)
    split_id = int(cfg["split_ids"][split])
    ds = JointH5Dataset(h5_path, {split_id}, cfg, training=False)
    if len(ds) == 0:
        return {
            "pred": np.empty((0,), dtype=np.float32),
            "y": np.empty((0,), dtype=np.float32),
            "cell_line_id": np.empty((0,), dtype=np.int16),
            "chrom_id": np.empty((0,), dtype=np.int16),
            "sample_pos": np.empty((0,), dtype=np.int64),
        }
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(cfg["training"].get("amp", False)) and device.type == "cuda"
    model = load_model(cfg, checkpoint_path, device)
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


def group_metrics(data: dict[str, np.ndarray], id_to_cell: dict[int, str], id_to_chrom: dict[int, str]) -> dict[str, Any]:
    pred = data["pred"]
    y = data["y"]
    cell = data["cell_line_id"]
    chrom = data["chrom_id"]
    if y.size == 0:
        return {
            "overall": {
                "pearson": float("nan"),
                "spearman": float("nan"),
                "insulation_pearson": float("nan"),
                "mse": float("nan"),
                "mae": float("nan"),
                "n": 0,
            },
            "per_cell": {},
            "per_chrom": {},
            "per_cell_chrom": {},
        }
    overall = regression_metrics(pred, y)
    out: dict[str, Any] = {
        "overall": {
            "pearson": overall.pearson,
            "spearman": overall.spearman,
            "insulation_pearson": overall.pearson,
            "mse": overall.mse,
            "mae": overall.mae,
            "n": int(y.size),
        },
        "per_cell": {},
        "per_chrom": {},
        "per_cell_chrom": {},
    }
    for cid in np.unique(cell):
        mask = cell == cid
        m = regression_metrics(pred[mask], y[mask])
        out["per_cell"][id_to_cell[int(cid)]] = {"pearson": m.pearson, "spearman": m.spearman, "insulation_pearson": m.pearson, "mse": m.mse, "mae": m.mae, "n": int(mask.sum())}
    for chid in np.unique(chrom):
        mask = chrom == chid
        m = regression_metrics(pred[mask], y[mask])
        out["per_chrom"][id_to_chrom[int(chid)]] = {"pearson": m.pearson, "spearman": m.spearman, "insulation_pearson": m.pearson, "mse": m.mse, "mae": m.mae, "n": int(mask.sum())}
    for cid in np.unique(cell):
        for chid in np.unique(chrom[cell == cid]):
            mask = (cell == cid) & (chrom == chid)
            if int(mask.sum()) < 3:
                continue
            m = regression_metrics(pred[mask], y[mask])
            key = f"{id_to_cell[int(cid)]}|{id_to_chrom[int(chid)]}"
            out["per_cell_chrom"][key] = {"pearson": m.pearson, "spearman": m.spearman, "insulation_pearson": m.pearson, "mse": m.mse, "mae": m.mae, "n": int(mask.sum())}
    return out


def save_predictions(path: Path, data: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def make_scatter(path: Path, data: dict[str, np.ndarray], title: str) -> None:
    if data["y"].size == 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pred = data["pred"]
    y = data["y"]
    rng = np.random.default_rng(13)
    idx = np.arange(y.size)
    if idx.size > 50000:
        idx = rng.choice(idx, size=50000, replace=False)
    plt.figure(figsize=(5, 5))
    plt.scatter(y[idx], pred[idx], s=2, alpha=0.25)
    plt.xlabel("True insulation")
    plt.ylabel("Predicted insulation")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"), dpi=600)
    plt.savefig(path.with_suffix(".pdf"))
    plt.close()


def make_bar(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(metrics["test_id"]["per_cell"].keys()) + list(metrics["test_loco"]["per_cell"].keys())
    values = [v["pearson"] for v in metrics["test_id"]["per_cell"].values()] + [v["pearson"] for v in metrics["test_loco"]["per_cell"].values()]
    plt.figure(figsize=(7, 4))
    plt.bar(labels, values)
    plt.ylabel("Pearson rho")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"), dpi=600)
    plt.savefig(path.with_suffix(".pdf"))
    plt.close()


def make_curve(path: Path, data: dict[str, np.ndarray], id_to_chrom: dict[int, str]) -> None:
    if data["y"].size == 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    chrom_ids = data["chrom_id"]
    chosen = int(chrom_ids[0])
    mask = chrom_ids == chosen
    pos = data["sample_pos"][mask]
    order = np.argsort(pos)
    take = order[: min(500, order.size)]
    plt.figure(figsize=(8, 3))
    plt.plot(pos[take], data["y"][mask][take], label="true", linewidth=1.0)
    plt.plot(pos[take], data["pred"][mask][take], label="pred", linewidth=1.0)
    plt.xlabel(f"{id_to_chrom[chosen]} position")
    plt.ylabel("Insulation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"), dpi=600)
    plt.savefig(path.with_suffix(".pdf"))
    plt.close()


def worst_regions(data: dict[str, np.ndarray], id_to_cell: dict[int, str], id_to_chrom: dict[int, str], n: int = 10) -> list[dict[str, Any]]:
    if data["y"].size == 0:
        return []
    err = np.abs(data["pred"] - data["y"])
    order = np.argsort(err)[::-1][:n]
    rows = []
    for idx in order:
        rows.append(
            {
                "cell_line": id_to_cell[int(data["cell_line_id"][idx])],
                "chrom": id_to_chrom[int(data["chrom_id"][idx])],
                "pos": int(data["sample_pos"][idx]),
                "pred": float(data["pred"][idx]),
                "target": float(data["y"][idx]),
                "abs_error": float(err[idx]),
            }
        )
    return rows


def write_summary(path: Path, cfg: dict[str, Any], metrics: dict[str, Any], worst: list[dict[str, Any]], ci: tuple[float, float]) -> None:
    gate = "ENTER_PHASE_2" if metrics["test_id"]["overall"]["pearson"] >= 0.70 else "DEBUG_REQUIRED" if metrics["test_id"]["overall"]["pearson"] >= 0.60 else "DATA_AUDIT_REQUIRED"
    stats_path = project_root() / cfg["paths"]["processed_stats"]
    data_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    lines = [
        "Phase 1 Summary",
        "===============",
        "",
        "Data",
        "----",
        "",
        f"- HDF5: `{cfg['paths']['joint_h5']}`",
        f"- Test-ID n: {metrics['test_id']['overall']['n']}",
        f"- Test-LOCO n: {metrics['test_loco']['overall']['n']}",
        "",
        "| Split | Samples |",
        "|---|---:|",
    ]
    for split, count in data_stats.get("by_split", {}).items():
        lines.append(f"| {split} | {count} |")
    lines.extend([
        "",
        "Baseline",
        "--------",
        "",
        f"- Architecture: {cfg['model']['architecture']}",
        f"- Hidden dim: {cfg['model']['hidden_dim']}",
        f"- Layers: {cfg['model']['n_layers']}",
        f"- Dropout: {cfg['model']['dropout']}",
        f"- Seed: {cfg['training']['seed']}",
        "",
        "Metrics",
        "-------",
        "",
        "| Split | Pearson | Spearman | MSE | MAE | n |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for split in ["test_id", "test_loco"]:
        row = metrics[split]["overall"]
        lines.append(f"| {split} | {row['pearson']:.6f} | {row['spearman']:.6f} | {row['mse']:.6f} | {row['mae']:.6f} | {row['n']} |")
    lines.extend(["", "Per-Cell Metrics", "----------------", "", "| Split | Cell line | Pearson | Spearman | MSE | n |", "|---|---|---:|---:|---:|---:|"])
    for split in ["test_id", "test_loco"]:
        for cell, row in metrics[split]["per_cell"].items():
            lines.append(f"| {split} | {cell} | {row['pearson']:.6f} | {row['spearman']:.6f} | {row['mse']:.6f} | {row['n']} |")
    lines.extend(["", "Per-Chrom Metrics", "-----------------", "", "| Split | Chrom | Pearson | Spearman | MSE | n |", "|---|---|---:|---:|---:|---:|"])
    for split in ["test_id", "test_loco"]:
        for chrom, row in metrics[split]["per_chrom"].items():
            lines.append(f"| {split} | {chrom} | {row['pearson']:.6f} | {row['spearman']:.6f} | {row['mse']:.6f} | {row['n']} |")
    lines.extend(["", "LOCO Bootstrap CI", "-----------------", "", f"- Pearson 95% CI: [{ci[0]:.6f}, {ci[1]:.6f}]", "", "Worst Regions", "-------------", ""])
    lines.append("| cell_line | chrom | pos | target | pred | abs_error |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for row in worst:
        lines.append(f"| {row['cell_line']} | {row['chrom']} | {row['pos']} | {row['target']:.6f} | {row['pred']:.6f} | {row['abs_error']:.6f} |")
    lines.extend(["", "Gate", "----", "", f"- Decision: `{gate}`"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if gate != "ENTER_PHASE_2":
        debug = path.parent / "phase_1_debug.md"
        debug.write_text(
            "\n".join(
                [
                    "Phase 1 Debug",
                    "=============",
                    "",
                    f"Decision: `{gate}`",
                    "",
                    f"Test-ID Pearson: {metrics['test_id']['overall']['pearson']:.6f}",
                    f"Test-LOCO Pearson: {metrics['test_loco']['overall']['pearson']:.6f}",
                    "",
                    "Observed training issue: lr=1e-3 caused non-finite loss until AMP was disabled, input clipping was tightened to 5, AdamW eps was raised, AMSGrad was enabled, and gradient clipping was tightened.",
                    "",
                    "Next debug action: audit cross-cell target scale and feature normalization before trying the single allowed architecture adjustment.",
                ]
            )
            + "\n",
            encoding="utf-8",
        )


def evaluate_baseline(cfg: dict[str, Any]) -> dict[str, Any]:
    root = project_root()
    checkpoint = resolve_path(cfg["paths"]["weight_dir"], root) / "best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    id_to_cell, id_to_chrom = load_maps(cfg)
    pred_dir = resolve_path(cfg["paths"]["predictions"], root)
    experiment_id = str(cfg["experiment"]["id"])
    prefix = "phase1_baseline" if experiment_id == "phase1_baseline" else experiment_id
    fig_dir = resolve_path(cfg["paths"]["figures"], root) / "phase1" / prefix
    test_id = predict_split(cfg, checkpoint, "test_id", int(cfg["training"]["batch_size"]))
    test_loco = predict_split(cfg, checkpoint, "test_loco", int(cfg["training"]["batch_size"]))
    save_predictions(pred_dir / f"{prefix}_test_id.npz", test_id)
    save_predictions(pred_dir / f"{prefix}_test_loco.npz", test_loco)
    metrics = {
        "test_id": group_metrics(test_id, id_to_cell, id_to_chrom),
        "test_loco": group_metrics(test_loco, id_to_cell, id_to_chrom),
    }
    if test_loco["y"].size >= 3:
        ci = bootstrap_pearson_ci(test_loco["pred"], test_loco["y"], n_boot=1000, seed=int(cfg["training"]["seed"]))
    else:
        ci = (float("nan"), float("nan"))
    metrics["test_loco"]["bootstrap_pearson_ci_95"] = [ci[0], ci[1]]
    worst = worst_regions(test_loco, id_to_cell, id_to_chrom, 10)
    metrics["test_loco"]["worst_regions"] = worst
    metrics_path = root / "results" / f"{prefix}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    make_scatter(fig_dir / "scatter_test_id", test_id, f"{prefix} Test-ID")
    make_scatter(fig_dir / "scatter_test_loco", test_loco, f"{prefix} Test-LOCO")
    make_bar(fig_dir / "per_cell_pearson", metrics)
    make_curve(fig_dir / "insulation_curve_test_loco", test_loco, id_to_chrom)
    summary_name = "phase_1_summary.md" if experiment_id == "phase1_baseline" else f"{prefix}_summary.md"
    write_summary(root / "reports" / summary_name, cfg, metrics, worst, ci)
    append_experiment_log(
        experiment_id=f"{cfg['experiment']['id']}_eval",
        config=cfg,
        seed=int(cfg["training"]["seed"]),
        rho_id=float(metrics["test_id"]["overall"]["pearson"]),
        rho_loco=float(metrics["test_loco"]["overall"]["pearson"]),
        notes="evaluation_complete",
    )
    log_progress(
        f"Step 3 evaluation completed rho_id={metrics['test_id']['overall']['pearson']:.6f} "
        f"rho_loco={metrics['test_loco']['overall']['pearson']:.6f}"
    )
    return metrics
