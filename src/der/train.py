"""Train the Directional Extrusion Residual (DER) model under the canonical LOCO protocol.

Model selection: best-by-val DEVIATION correlation on the SOURCE val set (chr8, leave-one-out
M0) -- NO target labels used for training/early-stop/selection. Best checkpoint saved to disk
and content-hashed. Test predictions (target cell, chr11/16/22) written for canonical eval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.der.data import build_der_loco
from src.der.model import DirectionalExtrusionResidual

ROOT = Path("/home/coder/DeepIS_v8")


def set_seed(seed: int):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pcorr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a - a.mean(); b = b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm() + 1e-8)


def _np_pearson(a, b) -> float:
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _loader(ds, batch, shuffle):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=0, drop_last=False)


@torch.no_grad()
def _eval_split(model, ds, device, batch=1024):
    model.eval()
    yh, yy, m0, ch, po = [], [], [], [], []
    for b in _loader(ds, batch, False):
        f = b["fine"].to(device); c = b["coarse"].to(device); mf = b["m0_feats"].to(device)
        out = model(f, c, mf)
        yh.append(out.cpu().numpy()); yy.append(b["y"].numpy()); m0.append(b["m0_feats"][:, 0].numpy())
        ch.append(b["chrom"].numpy()); po.append(b["pos"].numpy())
    yh = np.concatenate(yh); yy = np.concatenate(yy); m0 = np.concatenate(m0)
    ch = np.concatenate(ch); po = np.concatenate(po)
    dev = _np_pearson(yh - m0, yy - m0)
    return {"y_hat": yh, "y": yy, "m0_y": m0, "chrom": ch, "pos": po, "deviation": dev}


def train_with_data(loco, target: str, seed: int, out_root: Path, hp: dict,
                    debug: int | None = None) -> dict:
    """Train one (target, seed) given a pre-built LOCO dataset (reused across seeds)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    t0 = time.time()
    model = DirectionalExtrusionResidual(
        directional=hp["directional"], consensus_differential=hp["consensus_differential"],
        barrier_input=hp["barrier_input"], barrier_hidden=hp["barrier_hidden"],
        barrier_layers=hp["barrier_layers"], wmax_coarse=hp["wmax_coarse"],
        use_free_residual=hp["use_free_residual"], readout=hp.get("readout", "exp"), mech_set=hp.get("mech_set", "full"),
        n_channels=19).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    recon_w, dev_w = hp["recon_w"], hp["dev_w"]
    max_epochs = hp["max_epochs"] if debug is None else 3
    patience = hp["patience"]

    best_val, best_state, best_epoch, bad = -2.0, None, -1, 0
    tr = _loader(loco.train, hp["batch_size"], True)
    for epoch in range(max_epochs):
        model.train()
        for b in tr:
            f = b["fine"].to(device); c = b["coarse"].to(device); mf = b["m0_feats"].to(device)
            y = b["y"].to(device); dy = b["delta_y"].to(device)
            y_hat = model(f, c, mf)
            delta_hat = y_hat - mf[:, 0]
            loss = recon_w * torch.mean((y_hat - y) ** 2) + dev_w * (1.0 - pcorr(delta_hat, dy))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp["grad_clip"])
            opt.step()
        val = _eval_split(model, loco.val, device)["deviation"]
        if np.isfinite(val) and val > best_val:
            best_val, best_epoch, bad = val, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= patience:
            break

    model.load_state_dict(best_state)
    test = _eval_split(model, loco.test, device)

    run = f"der_{hp['variant']}_{target}_seed{seed}"
    wdir = out_root / "weights" / run
    wdir.mkdir(parents=True, exist_ok=True)
    ckpt = wdir / "best.pt"
    torch.save(best_state, ckpt)
    h = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    cfg = {"variant": hp["variant"], "target": target, "seed": seed, "hp": hp,
           "n_params": model.count_parameters(), "best_epoch": best_epoch,
           "val_deviation": round(float(best_val), 5), "test_deviation_raw": round(float(test["deviation"]), 5),
           "n_test": int(test["y"].size), "ckpt_sha256": h, "train_seconds": round(time.time() - t0, 1)}
    (wdir / "config.json").write_text(json.dumps(cfg, indent=2))

    pdir = out_root / "results" / "der" / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez(pdir / f"{run}_test.npz", y_hat=test["y_hat"], y=test["y"], m0_y=test["m0_y"],
             delta_hat=test["y_hat"] - test["m0_y"], chrom=test["chrom"], pos=test["pos"],
             cell=np.full(test["y"].size, -1, np.int64))
    print(f"[{run}] params={cfg['n_params']} best_epoch={best_epoch} val_dev={best_val:.4f} "
          f"test_dev_raw={test['deviation']:.4f} {cfg['train_seconds']}s sha={h[:12]}", flush=True)
    return cfg


def train_one(target: str, seed: int, out_root: Path, hp: dict, debug: int | None = None) -> dict:
    loco = build_der_loco(target, clip=hp.get("clip", 5.0), debug_max_per_chrom=debug)
    return train_with_data(loco, target, seed, out_root, hp, debug=debug)


DEFAULT_HP = {
    "variant": "full", "directional": True, "consensus_differential": True,
    "barrier_input": "mechanistic", "barrier_hidden": 64, "barrier_layers": 3,
    "wmax_coarse": 150, "use_free_residual": False, "readout": "exp",
    "clip": 5.0, "lr": 3e-4, "weight_decay": 1e-4, "batch_size": 256, "grad_clip": 0.5,
    "recon_w": 1.0, "dev_w": 1.5, "max_epochs": 60, "patience": 8,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variant", default="full")
    ap.add_argument("--debug", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT))
    # overridable hp
    for k in ("directional", "consensus_differential", "use_free_residual"):
        ap.add_argument(f"--{k}", type=lambda s: s.lower() == "true", default=None)
    ap.add_argument("--barrier_input", default=None)
    ap.add_argument("--readout", default=None)
    ap.add_argument("--mech_set", default=None)
    ap.add_argument("--wmax_coarse", type=int, default=None)
    ap.add_argument("--dev_w", type=float, default=None)
    args = ap.parse_args()
    hp = dict(DEFAULT_HP); hp["variant"] = args.variant
    for k in ("directional", "consensus_differential", "use_free_residual", "barrier_input",
              "readout", "mech_set", "wmax_coarse", "dev_w"):
        v = getattr(args, k)
        if v is not None:
            hp[k] = v
    train_one(args.target, args.seed, Path(args.out), hp, debug=args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
