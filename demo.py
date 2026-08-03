#!/usr/bin/env python3
"""Minimal end-to-end check: load the example slice, build EpiInsula, predict.

    python demo.py

Runs on CPU in a few seconds. Without a checkpoint this is only an architecture
and tensor-shape smoke test. With a training ``best.pt``, preprocessing is
reconstructed from the checkpoint before prediction.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from epiinsula.checkpoint import load_checkpoint
from epiinsula.model import DilatedISRegressor, ModelConfig

ROOT = Path(__file__).resolve().parent


def _cell_key(mapping: dict, label: str) -> str:
    normalized = "".join(character.lower() for character in label if character.isalnum())
    matches = [
        key for key in mapping
        if "".join(character.lower() for character in key if character.isalnum()) == normalized
    ]
    if len(matches) != 1:
        raise KeyError(f"checkpoint has no unique scaler entry for cell {label!r}")
    return matches[0]


def preprocess_from_checkpoint(X: np.ndarray, checkpoint: dict, cell: str) -> np.ndarray:
    data_config = checkpoint.get("data_config")
    if not isinstance(data_config, dict):
        raise ValueError("checkpoint is missing data_config")
    channels = tuple(int(index) for index in data_config.get("epi_channels", range(X.shape[1])))
    if len(channels) != X.shape[1]:
        raise ValueError(
            f"checkpoint expects {len(channels)} input tracks, example has {X.shape[1]}"
        )
    transformed = X.astype(np.float32, copy=True)
    scaling = data_config.get("input_scaling", "legacy_h5")
    if scaling == "train_robust":
        standardizer = checkpoint.get("input_standardizer")
        if not isinstance(standardizer, dict):
            raise ValueError("train_robust checkpoint is missing input_standardizer")
        key = _cell_key(standardizer["center"], cell)
        center = standardizer["center"][key]
        scale = standardizer["scale"][key]
        for local_index, channel_id in enumerate(channels):
            channel_key = str(channel_id)
            denominator = float(scale[channel_key])
            if not np.isfinite(denominator) or denominator <= 0:
                raise ValueError(f"invalid scale for channel {channel_id}: {denominator}")
            transformed[:, local_index, :] -= float(center[channel_key])
            transformed[:, local_index, :] /= denominator
    elif scaling != "legacy_h5":
        raise ValueError(f"unsupported checkpoint input_scaling: {scaling!r}")
    if bool(data_config.get("use_arcsinh", True)):
        transformed = np.arcsinh(transformed)
    clip = float(data_config.get("input_clip", 30.0))
    np.clip(transformed, -clip, clip, out=transformed)
    train_config = checkpoint.get("train_config", {})
    expected_bins = int(train_config.get("coarse_half_kb", transformed.shape[-1] // 2)) * 2
    if expected_bins > transformed.shape[-1]:
        raise ValueError(
            f"checkpoint expects {expected_bins} bins, example has {transformed.shape[-1]}"
        )
    if expected_bins < transformed.shape[-1]:
        start = (transformed.shape[-1] - expected_bins) // 2
        transformed = transformed[:, :, start:start + expected_bins]
    return transformed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "example_data/gm12878_chr1_example.npz"))
    ap.add_argument("--checkpoint", default=None, help="a reference-training best.pt")
    args = ap.parse_args()

    with np.load(args.data, allow_pickle=False) as data:
        X = data["X"].copy()
        y = data["y"].copy()
        cell = str(data["cell"].item())
        chrom = str(data["chrom"].item())
        tracks = [str(item) for item in data["tracks"].tolist()]
    print(f"example: {X.shape[0]} windows of {X.shape[1]} tracks x {X.shape[2]} bins "
          f"({cell}, {chrom})")
    print(f"tracks : {', '.join(tracks)}")

    checkpoint = None
    model_config = ModelConfig()
    model_input = np.arcsinh(X.astype(np.float32, copy=True))
    np.clip(model_input, -30.0, 30.0, out=model_input)
    if args.checkpoint:
        checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
        if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
            raise ValueError("--checkpoint must be a training best.pt with model_state")
        if checkpoint.get("backbone", "cnn") != "cnn":
            raise ValueError("demo.py accepts only reference-CNN checkpoints")
        model_config = ModelConfig(**checkpoint.get("model_config", {}))
        model_input = preprocess_from_checkpoint(X, checkpoint, cell)
    model = DilatedISRegressor(model_config).eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"model  : 1-D dilated residual CNN, {n:,} parameters")

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"])
        print(f"weights: {args.checkpoint}")
    else:
        print("weights: none (randomly initialized; shape check only)")

    with torch.no_grad():
        pred = model(torch.from_numpy(model_input)).numpy()
    if checkpoint is not None:
        standardizer = checkpoint.get("y_standardizer")
        if not isinstance(standardizer, dict):
            raise ValueError("checkpoint is missing y_standardizer")
        key = _cell_key(standardizer["mean"], cell)
        pred = pred * float(standardizer["std"][key]) + float(standardizer["mean"][key])
    print(f"output : {pred.shape}, range {pred.min():.3f} to {pred.max():.3f}")
    if checkpoint is not None:
        r = float(np.corrcoef(pred, y)[0, 1])
        print(f"Pearson correlation with the measured insulation score: {r:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
