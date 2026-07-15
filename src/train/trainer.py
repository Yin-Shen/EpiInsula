from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from src.data.fold_scaler import rescale_loaded_inputs
from src.data.split_index import effective_split_ids
from src.models.baseline import Phase1FiLMBaseline, write_model_config
from src.train.v6_dual_baseline import append_experiment_log
from src.utils.config import derived_channel_specs, input_channel_names, model_input_channel_count, project_root, resolve_path
from src.utils.progress import log_progress
from src.utils.seed import set_seed


def h5_channel_indices(cfg: dict[str, Any] | None, n_channels: int) -> list[int]:
    if cfg is None:
        return list(range(n_channels))
    values = cfg.get("data", {}).get("h5_channel_indices")
    if values is None:
        return list(range(n_channels))
    idx = [int(value) for value in values]
    if not idx:
        raise ValueError("data.h5_channel_indices is empty")
    if min(idx) < 0 or max(idx) >= n_channels:
        raise ValueError(f"data.h5_channel_indices out of range for {n_channels} channels: {idx}")
    return idx


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: float) -> torch.Tensor:
        ctx.weight = float(weight)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.weight * grad_output, None


def gradient_reverse(x: torch.Tensor, weight: float) -> torch.Tensor:
    return GradientReverse.apply(x, weight)


class JointH5Dataset(Dataset):
    def __init__(self, h5_path: Path, split_ids: set[int], cfg: dict[str, Any] | None = None, training: bool = False) -> None:
        with h5py.File(h5_path, "r") as h5:
            split = effective_split_ids(h5, cfg)
            valid = h5["valid_mask"][:].astype(bool)
            idx = np.where(np.isin(split, list(split_ids)) & valid)[0]
            channel_idx = h5_channel_indices(cfg, int(h5["X_fine"].shape[1]))
            self.fine = h5["X_fine"][idx].astype(np.float32)[:, channel_idx, :]
            self.coarse = h5["X_coarse"][idx].astype(np.float32)[:, channel_idx, :]
            self.y = h5["y"][idx].astype(np.float32)
            self.cell = h5["cell_line_id"][idx].astype(np.int64)
            self.chrom = h5["chrom_id"][idx].astype(np.int64)
            self.pos = h5["sample_pos"][idx].astype(np.int64)
        self.use_smooth_aux = bool(training and cfg and cfg["training"].get("local_smooth_loss", {}).get("enabled", False))
        if self.use_smooth_aux:
            radius = int(cfg["training"]["local_smooth_loss"].get("radius", 2))
            self.smooth_y = make_local_smooth_target(self.y, self.cell, self.chrom, self.pos, radius).astype(np.float32)
        else:
            self.smooth_y = None
        if cfg is not None:
            self.fine, self.coarse = rescale_loaded_inputs(self.fine, self.coarse, cfg)
        self.rc_aug = bool(training and cfg and cfg["training"].get("reverse_complement_aug", False))
        self.rc_prob = float(cfg["training"].get("reverse_complement_prob", 0.5)) if cfg else 0.0
        self.rc_pairs = channel_swap_pairs(input_channel_names(cfg)) if cfg else []
        sj = (cfg or {}).get("training", {}).get("scale_jitter", {}) if cfg else {}
        self.scale_jitter = bool(training and sj.get("enabled", False))
        self.sj_sigma = float(sj.get("sigma", 0.25))
        self.sj_shift = float(sj.get("shift", 0.1))
        self.sj_nepi = int(sj.get("n_epi", len(cfg["signals"]["active"]))) if cfg else 0
        self.use_anchor_delta = bool(cfg and cfg.get("model", {}).get("use_anchor_delta", False))
        self.anchor = None
        if self.use_anchor_delta:
            self._build_anchor_delta(h5_path, cfg)

    def _build_anchor_delta(self, h5_path: Path, cfg: dict[str, Any]) -> None:
        """AnchorDelta: anchor(b,c)=leave-one-out mean over TRAINING cells of z(IS) at bin b;
        supervise delta = z(IS_c) - anchor. Built from the FULL h5 (training-cell rows exist
        at the held-out cell's test bins). Per-fold training cells only -> no LOCO leakage."""
        root = project_root()
        cell_map = json.loads(resolve_path(cfg["paths"]["cell_line_map"], root).read_text(encoding="utf-8"))
        train_names = cfg["splits"].get("loco_train_cell_lines") or cfg["splits"].get("id_train_cell_lines") or list(cell_map)
        train_ids = [int(cell_map[n]) for n in train_names if n in cell_map]
        BIG = np.int64(1_000_000_000)
        with h5py.File(h5_path, "r") as h5:
            Yf = h5["y"][:].astype(np.float64)
            Cf = h5["cell_line_id"][:].astype(np.int64)
            CHf = h5["chrom_id"][:].astype(np.int64)
            Pf = h5["sample_pos"][:].astype(np.int64)
            Vf = h5["valid_mask"][:].astype(bool)
        ncell = int(Cf.max()) + 1
        zmean = np.zeros(ncell); zstd = np.ones(ncell)
        for c in range(ncell):
            m = (Cf == c) & Vf
            if m.any():
                zmean[c] = Yf[m].mean(); zstd[c] = Yf[m].std() + 1e-8
        Yz_f = (Yf - zmean[Cf]) / zstd[Cf]
        trmask = np.isin(Cf, train_ids) & Vf
        keys_tr = CHf[trmask] * BIG + Pf[trmask]
        yz_tr = Yz_f[trmask]
        uk, inv = np.unique(keys_tr, return_inverse=True)
        sum_z = np.bincount(inv, weights=yz_tr)
        cnt = np.bincount(inv).astype(np.float64)
        keys_load = self.chrom.astype(np.int64) * BIG + self.pos.astype(np.int64)
        posu = np.clip(np.searchsorted(uk, keys_load), 0, len(uk) - 1)
        found = uk[posu] == keys_load
        tot_sum = np.where(found, sum_z[posu], 0.0)
        tot_cnt = np.where(found, cnt[posu], 0.0)
        yz_load = (self.y.astype(np.float64) - zmean[self.cell]) / zstd[self.cell]
        is_tr = np.isin(self.cell, train_ids)
        num = tot_sum - np.where(is_tr, yz_load, 0.0)
        den = tot_cnt - np.where(is_tr, 1.0, 0.0)
        anchor = np.divide(num, den, out=np.full_like(num, np.nan), where=den >= 1.0)
        self.y_raw = self.y.copy()
        self.y_z = yz_load.astype(np.float32)
        self.zmean = zmean.astype(np.float32)
        self.zstd = zstd.astype(np.float32)
        delta = yz_load - anchor
        bad = ~np.isfinite(delta)
        delta[bad] = 0.0
        anchor[bad] = yz_load[bad]
        self.anchor = anchor.astype(np.float32)
        self.y = delta.astype(np.float32)  # trainer supervises model output (delta) against this

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int):
        fine = self.fine[idx]
        coarse = self.coarse[idx]
        if self.rc_aug and np.random.random() < self.rc_prob:
            fine = fine[:, ::-1].copy()
            coarse = coarse[:, ::-1].copy()
            for left, right in self.rc_pairs:
                fine_left = fine[left].copy()
                coarse_left = coarse[left].copy()
                fine[left] = fine[right]
                fine[right] = fine_left
                coarse[left] = coarse[right]
                coarse[right] = coarse_left
        if self.scale_jitter and self.sj_nepi > 0:
            ne = self.sj_nepi
            scale = np.exp(np.random.normal(0.0, self.sj_sigma, (ne, 1))).astype(np.float32)
            shift = np.random.normal(0.0, self.sj_shift, (ne, 1)).astype(np.float32)
            fine = fine.copy()
            coarse = coarse.copy()
            fine[:ne] = fine[:ne] * scale + shift
            coarse[:ne] = coarse[:ne] * scale + shift
        item = (
            torch.from_numpy(fine),
            torch.from_numpy(coarse),
            torch.tensor(self.cell[idx], dtype=torch.long),
            torch.tensor(self.y[idx], dtype=torch.float32),
            torch.tensor(self.chrom[idx], dtype=torch.long),
            torch.tensor(self.pos[idx], dtype=torch.long),
        )
        if self.use_smooth_aux:
            return item + (torch.tensor(self.smooth_y[idx], dtype=torch.float32),)
        return item


def make_local_smooth_target(y: np.ndarray, cell: np.ndarray, chrom: np.ndarray, pos: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return y.copy()
    out = y.copy()
    kernel = np.ones(radius * 2 + 1, dtype=np.float32) / float(radius * 2 + 1)
    for cell_id in np.unique(cell):
        cell_mask = cell == cell_id
        for chrom_id in np.unique(chrom[cell_mask]):
            idx = np.where(cell_mask & (chrom == chrom_id))[0]
            order = idx[np.argsort(pos[idx])]
            values = y[order].astype(np.float32)
            if values.size <= 1:
                continue
            padded = np.pad(values, (radius, radius), mode="edge")
            out[order] = np.convolve(padded, kernel, mode="valid")
    return out


def channel_swap_pairs(names: list[str]) -> list[tuple[int, int]]:
    pairs = []
    lookup = {name: i for i, name in enumerate(names)}
    for left, right in [("SEQ_A", "SEQ_T"), ("SEQ_C", "SEQ_G"), ("SEQ_CTCF_FWD", "SEQ_CTCF_REV")]:
        if left in lookup and right in lookup:
            pairs.append((lookup[left], lookup[right]))
    return pairs


def tensor_gradient(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    if x.shape[-1] <= 1:
        return out
    out[..., 1:-1] = 0.5 * (x[..., 2:] - x[..., :-2])
    out[..., 0] = x[..., 1] - x[..., 0]
    out[..., -1] = x[..., -1] - x[..., -2]
    return out


def augment_derived_channels(fine: torch.Tensor, coarse: torch.Tensor, cfg: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    specs = derived_channel_specs(cfg)
    if not specs:
        return fine, coarse
    lookup = {name: i for i, name in enumerate(input_channel_names(cfg))}
    fine_parts = []
    coarse_parts = []
    for spec in specs:
        idx = lookup[str(spec["source"])]
        op = str(spec["op"])
        f = fine[:, idx : idx + 1, :]
        c = coarse[:, idx : idx + 1, :]
        if op == "gradient":
            fine_parts.append(tensor_gradient(f))
            coarse_parts.append(tensor_gradient(c))
        elif op == "abs_gradient":
            fine_parts.append(tensor_gradient(f).abs())
            coarse_parts.append(tensor_gradient(c).abs())
        elif op == "curvature":
            fine_parts.append(tensor_gradient(tensor_gradient(f)))
            coarse_parts.append(tensor_gradient(tensor_gradient(c)))
        else:
            raise ValueError(f"unknown derived channel op: {op}")
    fine_aug = torch.cat([fine] + fine_parts, dim=1)
    coarse_aug = torch.cat([coarse] + coarse_parts, dim=1)
    clip_value = float(cfg.get("derived_channels", {}).get("clip_value", 0.0))
    if clip_value > 0.0:
        fine_aug = fine_aug.clamp(-clip_value, clip_value)
        coarse_aug = coarse_aug.clamp(-clip_value, clip_value)
    return fine_aug, coarse_aug


class ImprovementEMA:
    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.initialized = False

    def update_on_improvement(self, model: torch.nn.Module) -> None:
        state = model.state_dict()
        if not self.initialized:
            self.shadow = {k: v.detach().cpu().clone() for k, v in state.items()}
            self.initialized = True
            return
        for key, value in state.items():
            current = value.detach().cpu()
            if torch.is_floating_point(current):
                self.shadow[key].mul_(self.decay).add_(current, alpha=1.0 - self.decay)
            else:
                self.shadow[key] = current.clone()


class BatchCellNormalizer:
    def __init__(self, cfg: dict[str, Any], device: torch.device) -> None:
        self.enabled = bool(cfg["training"].get("runtime_cell_norm", False))
        if not self.enabled:
            return
        stats_path = resolve_path(cfg["training"]["runtime_cell_norm_stats"], project_root())
        payload = json.loads(stats_path.read_text(encoding="utf-8"))
        cell_map = payload["cell_line_map"]
        n_cells = len(cell_map)
        n_signals = len(payload["signals"])
        fine_mean = torch.zeros((n_cells, n_signals), dtype=torch.float32, device=device)
        fine_std = torch.ones((n_cells, n_signals), dtype=torch.float32, device=device)
        coarse_mean = torch.zeros((n_cells, n_signals), dtype=torch.float32, device=device)
        coarse_std = torch.ones((n_cells, n_signals), dtype=torch.float32, device=device)
        for cell_name, cell_id in cell_map.items():
            cid = int(cell_id)
            fine_mean[cid] = torch.tensor(payload["fine_mean"][cell_name], dtype=torch.float32, device=device)
            fine_std[cid] = torch.tensor(payload["fine_std"][cell_name], dtype=torch.float32, device=device).clamp_min(1e-4)
            coarse_mean[cid] = torch.tensor(payload["coarse_mean"][cell_name], dtype=torch.float32, device=device)
            coarse_std[cid] = torch.tensor(payload["coarse_std"][cell_name], dtype=torch.float32, device=device).clamp_min(1e-4)
        self.fine_mean = fine_mean
        self.fine_std = fine_std
        self.coarse_mean = coarse_mean
        self.coarse_std = coarse_std

    def __call__(self, fine: torch.Tensor, coarse: torch.Tensor, cell: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.enabled:
            return fine, coarse
        fm = self.fine_mean[cell].unsqueeze(-1)
        fs = self.fine_std[cell].unsqueeze(-1)
        cm = self.coarse_mean[cell].unsqueeze(-1)
        cs = self.coarse_std[cell].unsqueeze(-1)
        return (fine - fm) / fs, (coarse - cm) / cs


@dataclass
class TrainResult:
    best_val_pearson: float
    best_epoch: int
    last_epoch: int
    best_path: Path
    last_path: Path


def pearson_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_center = pred - pred.mean()
    target_center = target - target.mean()
    denom = (pred_center.norm() * target_center.norm()).clamp_min(1e-8)
    corr = torch.sum(pred_center * target_center) / denom
    return 1.0 - corr.clamp(-1.0, 1.0)


def grouped_pearson_loss(pred: torch.Tensor, target: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
    losses = []
    for value in torch.unique(group):
        mask = group == value
        if int(mask.sum().item()) > 1:
            losses.append(pearson_loss(pred[mask], target[mask]))
    if not losses:
        return pearson_loss(pred, target)
    return torch.stack(losses).mean()


def grouped_huber_loss(pred: torch.Tensor, target: torch.Tensor, group: torch.Tensor, delta: float) -> torch.Tensor:
    losses = []
    for value in torch.unique(group):
        mask = group == value
        if int(mask.sum().item()) > 0:
            losses.append(F.huber_loss(pred[mask], target[mask], delta=delta))
    if not losses:
        return F.huber_loss(pred, target, delta=delta)
    return torch.stack(losses).mean()


def supervised_loss(pred: torch.Tensor, target: torch.Tensor, cell: torch.Tensor, chrom: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
    delta = float(cfg["training"]["huber_delta"])
    pearson_weight = float(cfg["training"]["pearson_weight"])
    chrom_item = cfg["training"].get("chrom_balanced_loss", {})
    if bool(chrom_item.get("enabled", False)):
        huber = grouped_huber_loss(pred, target, chrom, delta) if bool(chrom_item.get("huber", True)) else F.huber_loss(pred, target, delta=delta)
        pearson = grouped_pearson_loss(pred, target, chrom) if bool(chrom_item.get("pearson", True)) else pearson_loss(pred, target)
        return huber + pearson_weight * pearson
    item = cfg["training"].get("cell_balanced_loss", {})
    if bool(item.get("enabled", False)):
        huber = grouped_huber_loss(pred, target, cell, delta) if bool(item.get("huber", True)) else F.huber_loss(pred, target, delta=delta)
        pearson = grouped_pearson_loss(pred, target, cell) if bool(item.get("pearson", True)) else pearson_loss(pred, target)
        return huber + pearson_weight * pearson
    huber = F.huber_loss(pred, target, delta=delta)
    return huber + pearson_weight * pearson_loss(pred, target)


def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    cfg: dict[str, Any],
    batch_normalizer: BatchCellNormalizer,
) -> dict[str, float]:
    model.eval()
    preds = []
    targets = []
    with torch.no_grad():
        for fine, coarse, cell, y, _, _ in loader:
            fine = fine.to(device, non_blocking=True)
            coarse = coarse.to(device, non_blocking=True)
            cell = cell.to(device, non_blocking=True)
            clip_value = float(cfg["training"].get("input_clip_value", 0.0))
            if clip_value > 0.0:
                fine = fine.clamp(-clip_value, clip_value)
                coarse = coarse.clamp(-clip_value, clip_value)
            fine, coarse = batch_normalizer(fine, coarse, cell)
            fine, coarse = augment_derived_channels(fine, coarse, cfg)
            with autocast(device_type=device.type, enabled=amp_enabled):
                pred = model(fine, coarse, cell)
            preds.append(pred.detach().cpu().numpy())
            targets.append(y.numpy())
    p = np.concatenate(preds)
    t = np.concatenate(targets)
    pearson = float(pearsonr(p, t).statistic) if np.std(p) > 0 and np.std(t) > 0 else 0.0
    spearman = float(spearmanr(p, t).statistic) if np.std(p) > 0 and np.std(t) > 0 else 0.0
    mse = float(np.mean((p - t) ** 2))
    return {"pearson": pearson, "spearman": spearman, "mse": mse}


def make_sampler(ds: JointH5Dataset, mode: str):
    if mode == "pooled":
        return None
    if mode not in {"per_cell", "per_chrom"}:
        raise ValueError(f"unknown sampling mode: {mode}")
    ids = ds.cell if mode == "per_cell" else ds.chrom
    weights = np.zeros(ids.shape[0], dtype=np.float64)
    for group_id in np.unique(ids):
        mask = ids == group_id
        weights[mask] = 1.0 / float(mask.sum())
    weights = weights / weights.sum()
    return WeightedRandomSampler(torch.from_numpy(weights).double(), num_samples=len(weights), replacement=True)


def count_trainable(module: torch.nn.Module | None) -> int:
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def make_domain_classifier(cfg: dict[str, Any], feature_dim: int, device: torch.device) -> torch.nn.Module | None:
    item = cfg["training"].get("domain_adversarial", {})
    if not bool(item.get("enabled", False)):
        return None
    hidden = int(item.get("hidden_dim", 256))
    dropout = float(item.get("dropout", 0.15))
    return torch.nn.Sequential(
        torch.nn.Linear(feature_dim, hidden),
        torch.nn.GELU(),
        torch.nn.Dropout(dropout),
        torch.nn.Linear(hidden, len(cfg["cell_lines"])),
    ).to(device)


def domain_moment_alignment_loss(features: torch.Tensor, cell: torch.Tensor, align_variance: bool) -> torch.Tensor:
    means = []
    variances = []
    for value in torch.unique(cell):
        mask = cell == value
        if int(mask.sum().item()) > 1:
            x = features[mask]
            means.append(x.mean(dim=0))
            if align_variance:
                variances.append(x.var(dim=0, unbiased=False))
    if len(means) <= 1:
        return features.new_tensor(0.0)
    mean_stack = torch.stack(means)
    center = mean_stack.mean(dim=0, keepdim=True)
    loss = F.mse_loss(mean_stack, center.expand_as(mean_stack))
    if align_variance and len(variances) > 1:
        var_stack = torch.stack(variances)
        var_center = var_stack.mean(dim=0, keepdim=True)
        loss = loss + 0.25 * F.mse_loss(var_stack, var_center.expand_as(var_stack))
    return loss


def domain_moment_alignment_lambda(cfg: dict[str, Any], epoch: int) -> float:
    item = cfg["training"].get("domain_moment_alignment", {})
    if not bool(item.get("enabled", False)):
        return 0.0
    max_weight = float(item.get("loss_weight", 0.0))
    warmup_epochs = max(1, int(item.get("warmup_epochs", 1)))
    return max_weight * min(1.0, float(epoch) / float(warmup_epochs))


def domain_adversarial_lambda(cfg: dict[str, Any], step: int, total_steps: int) -> float:
    item = cfg["training"].get("domain_adversarial", {})
    max_value = float(item.get("grl_max_lambda", 0.0))
    if max_value <= 0.0:
        return 0.0
    progress = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))
    return max_value * float(2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0)


def run_training(cfg: dict[str, Any]) -> TrainResult:
    set_seed(int(cfg["training"]["seed"]))
    root = project_root()
    h5_path = resolve_path(cfg["paths"]["joint_h5"], root)
    run_dir = resolve_path(cfg["paths"]["run_dir"], root)
    weight_dir = resolve_path(cfg["paths"]["weight_dir"], root)
    run_dir.mkdir(parents=True, exist_ok=True)
    weight_dir.mkdir(parents=True, exist_ok=True)
    split_ids = cfg["split_ids"]
    train_ds = JointH5Dataset(h5_path, {int(split_ids["train"])}, cfg, training=True)
    val_ds = JointH5Dataset(h5_path, {int(split_ids["val"])}, cfg, training=False)
    sampler = make_sampler(train_ds, cfg["sampling"]["default_mode"])
    shuffle = sampler is None
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=int(cfg["training"]["num_workers"]),
        pin_memory=bool(cfg["training"]["pin_memory"]),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["training"]["num_workers"]),
        pin_memory=bool(cfg["training"]["pin_memory"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(cfg["training"].get("amp", False)) and device.type == "cuda"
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
    ).to(device)
    feature_dim = int(getattr(model, "pooled_feature_dim", int(cfg["model"]["hidden_dim"]) * 3))
    domain_classifier = make_domain_classifier(cfg, feature_dim, device)
    batch_normalizer = BatchCellNormalizer(cfg, device)
    params_m = (count_trainable(model) + count_trainable(domain_classifier)) / 1e6
    write_model_config(resolve_path(cfg["paths"]["config_record"], root), model, cfg)
    opt_params = list(model.parameters())
    if domain_classifier is not None:
        opt_params += list(domain_classifier.parameters())
    optimizer = torch.optim.AdamW(
        opt_params,
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
        eps=float(cfg["training"].get("adam_eps", 1e-8)),
        amsgrad=bool(cfg["training"].get("adam_amsgrad", False)),
    )
    total_steps = max(1, len(train_loader) * int(cfg["training"]["max_epochs"]))
    warmup_steps = max(1, len(train_loader) * int(cfg["training"]["warmup_epochs"]))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler(enabled=amp_enabled)
    ema = ImprovementEMA(model, float(cfg["training"]["ema_decay"]))
    writer = SummaryWriter(str(run_dir / "tensorboard"))
    csv_path = run_dir / "epochs.csv"
    best_val = -1.0
    best_epoch = 0
    no_improve = 0
    global_step = 0
    best_path = weight_dir / "best.pt"
    last_path = weight_dir / "last.pt"
    archive_existing_checkpoint(best_path)
    archive_existing_checkpoint(last_path)
    log_progress(f"Step 2 training started params_m={params_m:.3f} train_n={len(train_ds)} val_n={len(val_ds)}")
    try:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer_csv = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_pearson", "val_spearman", "val_mse", "lr", "seconds"])
            writer_csv.writeheader()
            for epoch in range(1, int(cfg["training"]["max_epochs"]) + 1):
                t0 = time.time()
                model.train()
                total_loss = 0.0
                n_batches = 0
                for batch in train_loader:
                    if len(batch) == 7:
                        fine, coarse, cell, y, chrom, _, smooth_y = batch
                    else:
                        fine, coarse, cell, y, chrom, _ = batch
                        smooth_y = None
                    fine = fine.to(device, non_blocking=True)
                    coarse = coarse.to(device, non_blocking=True)
                    clip_value = float(cfg["training"].get("input_clip_value", 0.0))
                    if clip_value > 0.0:
                        fine = fine.clamp(-clip_value, clip_value)
                        coarse = coarse.clamp(-clip_value, clip_value)
                    cell = cell.to(device, non_blocking=True)
                    chrom = chrom.to(device, non_blocking=True)
                    fine, coarse = batch_normalizer(fine, coarse, cell)
                    fine, coarse = augment_derived_channels(fine, coarse, cfg)
                    y = y.to(device, non_blocking=True)
                    if smooth_y is not None:
                        smooth_y = smooth_y.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with autocast(device_type=device.type, enabled=amp_enabled):
                        use_moment_alignment = bool(cfg["training"].get("domain_moment_alignment", {}).get("enabled", False))
                        if domain_classifier is not None or use_moment_alignment:
                            pred, features = model(fine, coarse, cell, return_features=True)
                        else:
                            pred = model(fine, coarse, cell)
                            features = None
                        loss = supervised_loss(pred, y, cell, chrom, cfg)
                        smooth_item = cfg["training"].get("local_smooth_loss", {})
                        if smooth_y is not None and bool(smooth_item.get("enabled", False)):
                            loss = loss + float(smooth_item.get("weight", 0.1)) * F.huber_loss(
                                pred,
                                smooth_y,
                                delta=float(smooth_item.get("huber_delta", cfg["training"]["huber_delta"])),
                            )
                        if domain_classifier is not None and features is not None:
                            item = cfg["training"].get("domain_adversarial", {})
                            grl = domain_adversarial_lambda(cfg, global_step, total_steps)
                            domain_logits = domain_classifier(gradient_reverse(features, grl))
                            domain_loss = F.cross_entropy(domain_logits, cell)
                            loss = loss + float(item.get("loss_weight", 0.1)) * domain_loss
                        if use_moment_alignment and features is not None:
                            item = cfg["training"].get("domain_moment_alignment", {})
                            moment_weight = domain_moment_alignment_lambda(cfg, epoch)
                            moment_loss = domain_moment_alignment_loss(features, cell, bool(item.get("align_variance", True)))
                            loss = loss + moment_weight * moment_loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss at epoch={epoch} global_step={global_step}")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"].get("grad_clip_norm", 1.0)))
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    global_step += 1
                    total_loss += float(loss.detach().cpu())
                    n_batches += 1
                train_loss = total_loss / max(1, n_batches)
                metrics = evaluate_loader(model, val_loader, device, amp_enabled, cfg, batch_normalizer)
                lr = float(optimizer.param_groups[0]["lr"])
                improved = metrics["pearson"] > best_val
                if improved:
                    best_val = metrics["pearson"]
                    best_epoch = epoch
                    no_improve = 0
                    ema.update_on_improvement(model)
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "domain_classifier_state_dict": domain_classifier.state_dict() if domain_classifier is not None else None,
                            "ema_state_dict": ema.shadow,
                            "config": cfg,
                            "epoch": epoch,
                            "val_metrics": metrics,
                            "parameter_count": model.count_parameters(),
                        },
                        best_path,
                    )
                else:
                    no_improve += 1
                row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_pearson": metrics["pearson"],
                    "val_spearman": metrics["spearman"],
                    "val_mse": metrics["mse"],
                    "lr": lr,
                    "seconds": time.time() - t0,
                }
                writer_csv.writerow(row)
                handle.flush()
                writer.add_scalar("loss/train", train_loss, epoch)
                writer.add_scalar("val/pearson", metrics["pearson"], epoch)
                writer.add_scalar("val/spearman", metrics["spearman"], epoch)
                writer.add_scalar("val/mse", metrics["mse"], epoch)
                writer.add_scalar("train/lr", lr, epoch)
                print(
                    f"epoch={epoch} loss={train_loss:.5f} val_pearson={metrics['pearson']:.5f} "
                    f"val_spearman={metrics['spearman']:.5f} val_mse={metrics['mse']:.5f} lr={lr:.6g} no_improve={no_improve}",
                    flush=True,
                )
                if no_improve >= int(cfg["training"]["patience"]):
                    log_progress(f"Step 2 early stop epoch={epoch} best_epoch={best_epoch} best_val={best_val:.6f}")
                    break
    except KeyboardInterrupt:
        log_progress(f"Step 2 interrupted epoch={best_epoch} best_val={best_val:.6f}")
        raise
    except Exception as exc:
        log_progress(f"Step 2 failed error={type(exc).__name__} message={exc} best_epoch={best_epoch} best_val={best_val:.6f}")
        raise
    finally:
        writer.close()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "domain_classifier_state_dict": domain_classifier.state_dict() if domain_classifier is not None else None,
            "ema_state_dict": ema.shadow,
            "config": cfg,
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_pearson": best_val,
            "parameter_count": model.count_parameters(),
        },
        last_path,
    )
    append_experiment_log(
        experiment_id=str(cfg["experiment"]["id"]),
        config=cfg,
        seed=int(cfg["training"]["seed"]),
        rho_id=None,
        rho_loco=None,
        notes=f"training_complete best_val_pearson={best_val:.6f} best_epoch={best_epoch}",
    )
    log_progress(f"Step 2 training completed best_epoch={best_epoch} best_val={best_val:.6f}")
    return TrainResult(best_val_pearson=best_val, best_epoch=best_epoch, last_epoch=epoch, best_path=best_path, last_path=last_path)


def archive_existing_checkpoint(path: Path) -> None:
    if not path.exists():
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archived = path.with_name(f"{path.stem}_archived_{stamp}{path.suffix}")
    path.rename(archived)
    log_progress(f"Step 2 archived existing checkpoint {path} -> {archived}")
