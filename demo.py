#!/usr/bin/env python3
"""Minimal end-to-end check: load the example slice, build EpiInsula, predict.

    python demo.py

Runs on CPU in a few seconds. An untrained network is used unless a checkpoint
is given, so the reported correlation is only meaningful with --checkpoint.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from epiinsula.model import DilatedISRegressor, ModelConfig

ROOT = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "example_data/gm12878_chr1_example.npz"))
    ap.add_argument("--checkpoint", default=None, help="a best.pt from scripts/run_crossval.py")
    args = ap.parse_args()

    d = np.load(args.data, allow_pickle=True)
    X, y = d["X"], d["y"]
    print(f"example: {X.shape[0]} windows of {X.shape[1]} tracks x {X.shape[2]} bins "
          f"({d['cell']}, {d['chrom']})")
    print(f"tracks : {', '.join(d['tracks'])}")

    model = DilatedISRegressor(ModelConfig()).eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"model  : 1-D dilated residual CNN, {n:,} parameters")

    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state["model"] if "model" in state else state)
        print(f"weights: {args.checkpoint}")
    else:
        print("weights: none (randomly initialised — train with scripts/run_crossval.py)")

    with torch.no_grad():
        pred = model(torch.from_numpy(np.arcsinh(X).clip(-30, 30))).numpy()
    print(f"output : {pred.shape}, range {pred.min():.3f} to {pred.max():.3f}")
    if args.checkpoint:
        r = float(np.corrcoef(pred, y)[0, 1])
        print(f"Pearson correlation with the measured insulation score: {r:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
