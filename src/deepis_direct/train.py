"""Training for EpiInsula: pooled multi-cell DIRECT insulation-score regression.

No consensus / deviation / leave-one-cell-out / extrusion. The model predicts the
(per-cell standardized) insulation score from six epigenomic tracks; checkpoint
selection uses the macro per-cell Pearson on the validation chromosome.

Run:
    python -m src.deepis_direct.train --cells h1hesc gm12878 imr90 k562 --seed 42
"""
from __future__ import annotations

import os

import argparse
import datetime as dt
import hashlib
import json
import math
import platform
import random
import shlex
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from src.deepis_direct.data import EPI_NAMES, DataConfig, DatasetBundle, build_datasets
from src.deepis_direct.model import DilatedISRegressor, ModelConfig

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_provenance() -> dict:
    source_files = [
        ROOT / "src/deepis_direct/train.py",
        ROOT / "src/deepis_direct/data.py",
        ROOT / "src/deepis_direct/model.py",
    ]
    return {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "cwd": str(Path.cwd().resolve()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "source_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in source_files
        },
        "git_commit": None,
        "git_note": "workspace is not a git repository at run time",
    }


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 60
    patience: int = 8
    warmup_epochs: int = 2
    pearson_weight: float = 0.3
    huber_beta: float = 1.0
    grad_clip: float = 1.0
    reverse_aug: bool = True
    coarse_half_kb: int = 250  # center-crop the +/-250kb coarse window to +/-this (1kb bins)
    amp: bool = True
    out_dir: str = "results/deepis_direct"
    tag: str = "percell"
    train_frac: float = 1.0
    init_from: str | None = None  # source checkpoint (best.pt) to warm-start weights
                                  # from, for cross-cell few-shot fine-tuning


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _batch_pearson_loss(pred: Tensor, target: Tensor) -> Tensor:
    pred = pred - pred.mean()
    target = target - target.mean()
    denom = pred.norm() * target.norm() + 1e-8
    return 1.0 - (pred * target).sum() / denom


def _lr_at(epoch: int, cfg: TrainConfig) -> float:
    if epoch < cfg.warmup_epochs:
        return cfg.lr * (epoch + 1) / max(1, cfg.warmup_epochs)
    progress = (epoch - cfg.warmup_epochs) / max(1, cfg.max_epochs - cfg.warmup_epochs)
    return 0.5 * cfg.lr * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _iter_batches(n: int, batch_size: int, shuffle: bool, rng: np.random.Generator):
    order = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]


@torch.inference_mode()
def evaluate_split(
    model: DilatedISRegressor,
    dataset,
    bundle: DatasetBundle,
    device: torch.device,
    batch_size: int,
) -> dict:
    model.eval()
    x = dataset.x
    preds = np.empty(dataset.y_raw.shape[0], dtype=np.float64)
    rng = np.random.default_rng(0)
    for idx in _iter_batches(x.shape[0], batch_size, False, rng):
        xb = torch.from_numpy(x[idx]).to(device)
        preds[idx] = model(xb).float().cpu().numpy()
    cells = bundle.config.cells
    per_cell: dict[str, float] = {}
    for cell_index, cell in enumerate(cells):
        mask = dataset.cell == cell_index
        if mask.sum() >= 3:
            per_cell[cell] = _pearson(preds[mask], dataset.y_std[mask])
    values = np.array([v for v in per_cell.values() if math.isfinite(v)], np.float64)
    return {
        "per_cell_pearson": per_cell,
        "macro_pearson": float(values.mean()) if values.size else float("nan"),
        "pooled_pearson": _pearson(preds, dataset.y_std.astype(np.float64)),
        "pred": preds,
    }


def train(
    model_config: ModelConfig,
    data_config: DataConfig,
    train_config: TrainConfig,
) -> dict:
    set_seed(train_config.seed)
    run_provenance = _run_provenance()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[load] building datasets for cells={data_config.cells}", flush=True)
    t0 = time.time()
    bundle = build_datasets(data_config)
    print(
        f"[load] train={len(bundle.train)} val={len(bundle.val)} test={len(bundle.test)} "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    full_bins = bundle.train.x.shape[-1]
    keep = train_config.coarse_half_kb * 2  # 1 kb bins
    if keep < full_bins:
        start = (full_bins - keep) // 2
        for ds in (bundle.train, bundle.val, bundle.test):
            ds.x = ds.x[:, :, start : start + keep]
        print(
            f"[crop] coarse window -> +/-{train_config.coarse_half_kb}kb "
            f"({keep}/{full_bins} bins)",
            flush=True,
        )

    model = DilatedISRegressor(model_config).to(device)
    if train_config.init_from is not None:
        # Warm-start from a source-cell checkpoint (cross-cell few-shot fine-tuning).
        # Architecture must match exactly (same tracks/width/depth); load_state_dict
        # strict=True guarantees this and fails loudly on any mismatch.
        ckpt = torch.load(train_config.init_from, map_location=device, weights_only=False)
        src_state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(src_state)
        print(f"[init-from] warm-started weights from {train_config.init_from}", flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config.lr, weight_decay=train_config.weight_decay
    )
    use_amp = train_config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(train_config.seed)

    train_x = bundle.train.x
    train_y = bundle.train.y_std
    n = train_x.shape[0]

    if train_config.train_frac < 1.0:
        sub_rng = np.random.default_rng(1000 + train_config.seed)
        n_keep = max(1, int(round(n * train_config.train_frac)))
        sub_idx = np.sort(sub_rng.choice(n, size=n_keep, replace=False))
        train_x = train_x[sub_idx]
        train_y = train_y[sub_idx]
        n = n_keep
        print(f"[frac] train subsampled to {train_config.train_frac} -> {n} loci", flush=True)

    best_macro = -float("inf")
    best_state = None
    best_epoch = -1
    epochs_no_improve = 0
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
                # Insulation at the window center is invariant to reversing the
                # genomic axis; flip all six tracks, keep the target.
                xb_np = np.ascontiguousarray(xb_np[:, :, ::-1])
            xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
            yb = torch.from_numpy(train_y[idx]).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model(xb)
                huber = torch.nn.functional.smooth_l1_loss(
                    pred.float(), yb, beta=train_config.huber_beta
                )
                pear = _batch_pearson_loss(pred.float(), yb)
                loss = huber + train_config.pearson_weight * pear
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))

        val = evaluate_split(
            model, bundle.val, bundle, device, train_config.batch_size
        )
        record = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": float(np.mean(losses)),
            "val_macro_pearson": val["macro_pearson"],
            "val_pooled_pearson": val["pooled_pearson"],
            "val_per_cell": val["per_cell_pearson"],
        }
        history.append(record)
        print(json.dumps(record), flush=True)

        if val["macro_pearson"] > best_macro:
            best_macro = val["macro_pearson"]
            best_epoch = epoch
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

    out_dir = ROOT / train_config.out_dir / f"{train_config.tag}_seed{train_config.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "model_config": asdict(model_config),
            "data_config": asdict(data_config),
            "train_config": asdict(train_config),
            "y_standardizer": {
                "mean": bundle.standardizer.mean,
                "std": bundle.standardizer.std,
            },
            "input_standardizer": (
                bundle.input_standardizer.as_dict()
                if bundle.input_standardizer is not None
                else None
            ),
            "run_provenance": run_provenance,
        },
        out_dir / "best.pt",
    )
    np.savez_compressed(
        out_dir / "test_predictions.npz",
        pred_std=test_pred,
        y_std=bundle.test.y_std,
        y_raw=bundle.test.y_raw,
        cell=bundle.test.cell,
        chrom=bundle.test.chrom,
        pos=bundle.test.pos,
    )
    summary = {
        "cells": list(data_config.cells),
        "best_epoch": best_epoch,
        "n_parameters": model.count_parameters(),
        "val_macro_pearson": best_macro,
        "test": test,
        "model_config": asdict(model_config),
        "data_config": {
            "cells": list(data_config.cells),
            "input_clip": data_config.input_clip,
            "use_arcsinh": data_config.use_arcsinh,
            "input_scaling": data_config.input_scaling,
            "input_source": data_config.input_source,
            "input_scaler_max_values_per_channel": (
                data_config.input_scaler_max_values_per_channel
            ),
            "variant": data_config.variant,
            "coarse_half_kb": train_config.coarse_half_kb,
            "epi_channels": list(data_config.epi_channels),
            "epi_channel_names": [EPI_NAMES[i] for i in data_config.epi_channels],
            # MUST be recorded: without this, downstream evaluation code that
            # rebuilds a DataConfig from this file (e.g. boundary.py) has no way
            # to tell a custom split was used, and silently falls back to the
            # split_id baked into the H5 at build time -- which for win1m is the
            # OLD chr11/16/22 split. For a run trained with --val-chroms/--test
            # -chroms overriding that default, evaluating against the fallback
            # default split means part of the "test" set is actually in this
            # run's TRAIN set (leakage), not a genuinely held-out chromosome.
            "val_chroms": list(data_config.val_chroms) if data_config.val_chroms is not None else None,
            "test_chroms": list(data_config.test_chroms) if data_config.test_chroms is not None else None,
        },
        "train_config": asdict(train_config),
        "y_standardizer": {"mean": bundle.standardizer.mean, "std": bundle.standardizer.std},
        "input_standardizer": (
            bundle.input_standardizer.as_dict()
            if bundle.input_standardizer is not None
            else None
        ),
        "run_provenance": run_provenance,
        "wall_time_sec": time.time() - t0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(json.dumps({"test": test, "best_epoch": best_epoch}, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", nargs="+", default=["h1hesc"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)  # reference recipe (was 0.1)
    parser.add_argument("--pearson-weight", type=float, default=0.3)
    parser.add_argument("--width", type=int, default=128)  # reference recipe, 583,681 params (was 192)
    parser.add_argument("--n-blocks", type=int, default=8)
    parser.add_argument("--max-dilation", type=int, default=10**9,
                        help="cap the geometric dilation schedule at this value "
                        "(per-scale receptive-field dose-response); default uncapped")
    parser.add_argument("--dilation-mode", choices=["geometric", "ones"], default="geometric",
                        help="geometric = 1,2,4,...,2^(n-1) (reference); ones = all dilation 1 "
                        "(backbone-ablation: remove dilation)")
    parser.add_argument("--residual", choices=["on", "off"], default="on",
                        help="off removes the residual add in every block (backbone-ablation)")
    parser.add_argument("--tag", default="percell")
    parser.add_argument("--variant", default="unified", help="H5 variant: unified (+/-250kb) or win500 (+/-500kb)")
    parser.add_argument("--coarse-half-kb", type=int, default=250)
    parser.add_argument(
        "--input-scaling",
        choices=["train_robust", "legacy_h5"],
        default="train_robust",
        help=(
            "train_robust fits an affine RobustScaler on runtime training "
            "chromosomes and is required for new scientific runs; legacy_h5 "
            "exists only to reproduce historical checkpoints"
        ),
    )
    parser.add_argument(
        "--input-source",
        choices=["h5_float32", "cache_float16"],
        default="h5_float32",
        help=(
            "h5_float32 is required for formal clean runs; cache_float16 is "
            "reserved for historical checkpoint reproduction or diagnostics"
        ),
    )
    parser.add_argument(
        "--input-scaler-max-values-per-channel",
        type=int,
        default=2_000_000,
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-reverse-aug", action="store_true")
    parser.add_argument("--val-chroms", nargs="*", type=int, default=None,
                        help="custom validation chromosome ids (chr1..22 = 0..21)")
    parser.add_argument("--test-chroms", nargs="*", type=int, default=None,
                        help="custom test chromosome ids; train = autosomes minus val/test")
    parser.add_argument(
        "--drop-channel", nargs="*", default=[], choices=list(EPI_NAMES),
        help="epigenomic track name(s) to EXCLUDE from the input (channel ablation, "
        "e.g. --drop-channel RAD21). May be repeated to drop more than one track "
        "(e.g. --drop-channel H3K4me1 H3K4me3 H3K27ac for a 'histones-out' run). "
        "Default: keep all six tracks.",
    )
    parser.add_argument("--train-frac", type=float, default=1.0,
                        help="fraction of train loci to use, seed-deterministic "
                        "(data-efficiency experiments); default 1.0 = full train set")
    parser.add_argument("--init-from", default=None,
                        help="path to a source-cell best.pt to warm-start weights from "
                        "(cross-cell few-shot fine-tuning); architecture must match")
    args = parser.parse_args()

    if len(args.cells) != 1:
        raise SystemExit(
            "EpiInsula is strictly per-cell: pass exactly one cell via --cells "
            "(no cross-cell training or transfer)."
        )

    if args.dilation_mode == "ones":
        dilations = (1,) * args.n_blocks
    else:
        # geometric 1,2,4,...; optionally capped at --max-dilation for a per-scale
        # (receptive-field) dose-response at strictly matched params and depth.
        dilations = tuple(min(2 ** i, args.max_dilation) for i in range(args.n_blocks))
    drop = set(args.drop_channel)
    epi_channels = tuple(i for i, name in enumerate(EPI_NAMES) if name not in drop)
    if not epi_channels:
        raise SystemExit("--drop-channel would remove all six input tracks; nothing left to train on.")
    data_config = DataConfig(
        cells=tuple(args.cells),
        variant=args.variant,
        val_chroms=tuple(args.val_chroms) if args.val_chroms is not None else None,
        test_chroms=tuple(args.test_chroms) if args.test_chroms is not None else None,
        epi_channels=epi_channels,
        input_scaling=args.input_scaling,
        input_source=args.input_source,
        input_scaler_max_values_per_channel=args.input_scaler_max_values_per_channel,
    )
    model_config = ModelConfig(
        n_tracks=len(epi_channels), width=args.width, dropout=args.dropout, dilations=dilations,
        residual=(args.residual == "on"),
    )
    train_config = TrainConfig(
        seed=args.seed,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        pearson_weight=args.pearson_weight,
        tag=args.tag,
        amp=not args.no_amp,
        reverse_aug=not args.no_reverse_aug,
        coarse_half_kb=args.coarse_half_kb,
        train_frac=args.train_frac,
        init_from=args.init_from,
    )
    train(model_config, data_config, train_config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
