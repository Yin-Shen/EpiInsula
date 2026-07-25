"""Standalone training driver for the architecture-ablation result (R3):
identical data pipeline / loss / optimizer / early-stopping / split as
src.deepis_direct.train, but with a swappable backbone
(cnn|transformer|hybrid|ssm) instead of hardcoding DilatedISRegressor.

This file is a thin wrapper: it imports and reuses
train._batch_pearson_loss, train._lr_at, train._iter_batches,
train.evaluate_split, train.set_seed VERBATIM (no reimplementation) and only
replaces the single line that instantiates the model, so a CNN run through
this script reproduces train.py's own numbers exactly (use --backbone cnn as
a sanity check before trusting the other three).

Usage (run from the package root, one GPU):

    PYTHONPATH=. python3 scripts/deepis_direct/train_backbone.py \
        --backbone transformer --cells h1hesc --seed 42 \
        --variant win1m --coarse-half-kb 700 --lr 3e-4 --dropout 0.3 \
        --weight-decay 1e-3 --val-chroms 7 --test-chroms 9 15 19 \
        --tag ARCH_transformer_h1hesc

Output layout matches train.py: results/deepis_direct/{tag}_seed{seed}/
    {best.pt, test_predictions.npz, summary.json, history.json}
so all existing downstream scripts (boundary.py, analyze_main_table_stats.py,
etc.) work unmodified on architecture-ablation runs too.
"""
from __future__ import annotations

import os

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import sys
ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
# Reuse verbatim from the reference trainer -- no reimplementation of the
# training loop, loss, LR schedule, or evaluation logic.
from src.deepis_direct.train import (
    TrainConfig, set_seed, evaluate_split, _lr_at, _iter_batches, _batch_pearson_loss,
)
from src.deepis_direct.data import EPI_NAMES, DataConfig, build_datasets
from src.deepis_direct.model import DilatedISRegressor, ModelConfig

# backbones.py must be placed at src/deepis_direct/backbones.py in the repo
# (see the accompanying "where to copy files" note) for this import to work.
from src.deepis_direct.backbones import BACKBONES, TransformerConfig, HybridConfig, SSMConfig


LOSS_CHOICES = ("huber_corr", "mse", "mse_corr")


def compute_loss(pred: torch.Tensor, yb: torch.Tensor, loss_name: str, cfg: TrainConfig):
    """Training loss selection for the --loss ablation.

    huber_corr (default) is bit-identical to train.py's hardcoded objective
    (Huber(beta) + pearson_weight * (1 - batch Pearson)); the other two swap
    the point term for MSE, with/without the same correlation term. The
    default path reproduces train.py's CNN numbers exactly.
    """
    pred = pred.float()
    if loss_name == "huber_corr":
        point = torch.nn.functional.smooth_l1_loss(pred, yb, beta=cfg.huber_beta)
        return point + cfg.pearson_weight * _batch_pearson_loss(pred, yb)
    if loss_name == "mse":
        return torch.nn.functional.mse_loss(pred, yb)
    if loss_name == "mse_corr":
        point = torch.nn.functional.mse_loss(pred, yb)
        return point + cfg.pearson_weight * _batch_pearson_loss(pred, yb)
    raise ValueError(f"unknown loss: {loss_name}")


def build_model(backbone: str, n_tracks: int, dropout: float):
    if backbone == "cnn":
        cfg = ModelConfig(n_tracks=n_tracks, width=128, dropout=dropout,
                           dilations=(1, 2, 4, 8, 16, 32, 64, 128))
        return DilatedISRegressor(cfg), asdict(cfg)
    cls, cfg_cls = BACKBONES[backbone]
    # override n_tracks/dropout on the default config for this backbone
    base = cfg_cls()
    kwargs = {**base.__dict__, "n_tracks": n_tracks, "dropout": dropout}
    cfg = cfg_cls(**kwargs)
    return cls(cfg), asdict(cfg) if hasattr(cfg, "__dict__") else vars(cfg)


def train_one(args) -> dict:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    drop = set(args.drop_channel)
    epi_channels = tuple(i for i, name in enumerate(EPI_NAMES) if name not in drop)
    data_config = DataConfig(
        cells=tuple(args.cells), variant=args.variant,
        val_chroms=tuple(args.val_chroms) if args.val_chroms is not None else None,
        test_chroms=tuple(args.test_chroms) if args.test_chroms is not None else None,
        epi_channels=epi_channels,
        input_scaling=args.input_scaling,
        input_source=args.input_source,
        input_scaler_max_values_per_channel=args.input_scaler_max_values_per_channel,
    )
    train_config = TrainConfig(
        seed=args.seed, max_epochs=args.max_epochs, patience=args.patience,
        batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
        pearson_weight=args.pearson_weight, tag=args.tag, amp=not args.no_amp,
        reverse_aug=not args.no_reverse_aug, coarse_half_kb=args.coarse_half_kb,
        train_frac=args.train_frac,
    )

    print(f"[load] building datasets for cells={data_config.cells}", flush=True)
    t0 = time.time()
    bundle = build_datasets(data_config)
    print(f"[load] train={len(bundle.train)} val={len(bundle.val)} test={len(bundle.test)} "
          f"in {time.time()-t0:.1f}s", flush=True)

    full_bins = bundle.train.x.shape[-1]
    keep = train_config.coarse_half_kb * 2
    if keep < full_bins:
        start = (full_bins - keep) // 2
        for ds in (bundle.train, bundle.val, bundle.test):
            ds.x = ds.x[:, :, start:start + keep]
        print(f"[crop] coarse window -> +/-{train_config.coarse_half_kb}kb ({keep}/{full_bins} bins)", flush=True)

    model, model_config_dict = build_model(args.backbone, len(epi_channels), args.dropout)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] backbone={args.backbone} n_parameters={n_params}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.lr, weight_decay=train_config.weight_decay)
    use_amp = train_config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(train_config.seed)

    train_x, train_y = bundle.train.x, bundle.train.y_std
    n = train_x.shape[0]

    if train_config.train_frac < 1.0:
        sub_rng = np.random.default_rng(1000 + train_config.seed)
        n_keep = max(1, int(round(n * train_config.train_frac)))
        sub_idx = np.sort(sub_rng.choice(n, size=n_keep, replace=False))
        train_x, train_y = train_x[sub_idx], train_y[sub_idx]
        n = n_keep
        print(f"[frac] train subsampled to {train_config.train_frac} -> {n} loci", flush=True)

    best_macro, best_state, best_epoch, epochs_no_improve = -float("inf"), None, -1, 0
    history = []

    for epoch in range(train_config.max_epochs):
        lr = _lr_at(epoch, train_config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        losses = []
        for idx in _iter_batches(n, train_config.batch_size, True, rng):
            xb_np = train_x[idx]
            if train_config.reverse_aug and rng.random() < 0.5:
                xb_np = np.ascontiguousarray(xb_np[:, :, ::-1])
            xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
            yb = torch.from_numpy(train_y[idx]).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model(xb)
                loss = compute_loss(pred, yb, args.loss, train_config)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))

        val = evaluate_split(model, bundle.val, bundle, device, train_config.batch_size)
        record = {"epoch": epoch, "lr": lr, "train_loss": float(np.mean(losses)),
                  "val_macro_pearson": val["macro_pearson"], "val_pooled_pearson": val["pooled_pearson"],
                  "val_per_cell": val["per_cell_pearson"]}
        history.append(record)
        print(json.dumps(record), flush=True)

        if val["macro_pearson"] > best_macro:
            best_macro, best_epoch = val["macro_pearson"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= train_config.patience:
            print(f"[stop] early stop at epoch {epoch}", flush=True)
            break

    if best_state is None:
        raise RuntimeError("no validation improvement recorded")
    model.load_state_dict(best_state)
    test = evaluate_split(model, bundle.test, bundle, device, train_config.batch_size)
    test_pred = test.pop("pred")

    out_dir = ROOT / "results/deepis_direct" / f"{train_config.tag}_seed{train_config.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best_state, "model_config": model_config_dict,
                "backbone": args.backbone,
                "data_config": asdict(data_config),
                "train_config": asdict(train_config),
                "y_standardizer": {"mean": bundle.standardizer.mean,
                                   "std": bundle.standardizer.std},
                "input_standardizer": (
                    bundle.input_standardizer.as_dict()
                    if bundle.input_standardizer is not None else None
                )},
               out_dir / "best.pt")
    np.savez_compressed(out_dir / "test_predictions.npz", pred_std=test_pred, y_std=bundle.test.y_std,
                         y_raw=bundle.test.y_raw, cell=bundle.test.cell, chrom=bundle.test.chrom, pos=bundle.test.pos)

    summary = {
        "backbone": args.backbone, "loss": args.loss, "cells": list(data_config.cells), "best_epoch": best_epoch,
        "n_parameters": n_params, "val_macro_pearson": best_macro, "test": test,
        "model_config": model_config_dict,
        "data_config": {
            "cells": list(data_config.cells), "variant": data_config.variant,
            "coarse_half_kb": train_config.coarse_half_kb, "epi_channels": list(data_config.epi_channels),
            "epi_channel_names": [EPI_NAMES[i] for i in data_config.epi_channels],
            "input_scaling": data_config.input_scaling,
            "input_source": data_config.input_source,
            "input_scaler_max_values_per_channel": (
                data_config.input_scaler_max_values_per_channel
            ),
            "val_chroms": list(data_config.val_chroms) if data_config.val_chroms is not None else None,
            "test_chroms": list(data_config.test_chroms) if data_config.test_chroms is not None else None,
        },
        "train_config": asdict(train_config),
        "y_standardizer": {"mean": bundle.standardizer.mean,
                           "std": bundle.standardizer.std},
        "input_standardizer": (
            bundle.input_standardizer.as_dict()
            if bundle.input_standardizer is not None else None
        ),
        "wall_time_sec": time.time() - t0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(json.dumps({"test": test, "best_epoch": best_epoch, "n_parameters": n_params}, indent=2), flush=True)
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", required=True, choices=["cnn", *sorted(BACKBONES)])
    p.add_argument("--loss", default="huber_corr", choices=list(LOSS_CHOICES),
                   help="training loss: huber_corr (default, = train.py's Huber+0.3*(1-Pearson)), "
                        "mse, or mse_corr (MSE+0.3*(1-Pearson)). Default reproduces train.py exactly.")
    p.add_argument("--cells", nargs="+", default=["h1hesc"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--pearson-weight", type=float, default=0.3)
    p.add_argument("--tag", required=True)
    p.add_argument("--variant", default="win1m")
    p.add_argument("--coarse-half-kb", type=int, default=700)
    p.add_argument("--input-scaling", choices=["train_robust", "legacy_h5"],
                   default="train_robust")
    p.add_argument("--input-source", choices=["h5_float32", "cache_float16"],
                   default="h5_float32")
    p.add_argument("--input-scaler-max-values-per-channel", type=int,
                   default=2_000_000)
    p.add_argument("--train-frac", type=float, default=1.0,
                   help="fraction of train loci, seed-deterministic (data-efficiency); default 1.0")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-reverse-aug", action="store_true")
    p.add_argument("--val-chroms", nargs="*", type=int, default=[7])
    p.add_argument("--test-chroms", nargs="*", type=int, default=[9, 15, 19])
    p.add_argument("--drop-channel", nargs="*", default=[], choices=list(EPI_NAMES))
    args = p.parse_args()
    if len(args.cells) != 1:
        raise SystemExit("pass exactly one cell via --cells (per-cell training only)")
    train_one(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
