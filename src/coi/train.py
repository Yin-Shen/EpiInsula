"""Train the Cohesin-Occupancy Insulation (COI) model under the canonical LOCO protocol.

Leakage contract (inherited from residual_data + canonical consensus):
  * train/val = SOURCE cells, leave-one-out M0; test = TARGET cell, full-source M0.
  * Model selection = best-by-val DEVIATION Pearson on the SOURCE val set (chr8, LOO M0).
    NO target labels enter training / early-stop / selection.
Outputs: SHA-256'd best checkpoint + config.json; aligned test predictions npz for the
canonical partial_deviation evaluation.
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

from src.coi.data import build_loco_data
from src.coi.model import CohesinOccupancyInsulation

ROOT = Path("/home/coder/DeepIS_v8")
CELL_KEYS = ("h1hesc", "gm12878", "imr90", "k562")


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
def _eval_split(model, ds, device, batch=2048):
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


DEFAULT_HP = {
    "variant": "coi_base",
    "scales": (1, 7, 21), "wmax": 150, "barrier_form": "gate", "readout": "exp",
    "use_cohesin": True, "use_accessibility": True, "use_cohesin_grad": False,
    "clip": 5.0, "lr": 5e-3, "weight_decay": 1e-5, "batch_size": 256, "grad_clip": 1.0,
    "recon_w": 1.0, "dev_w": 1.5, "max_epochs": 80, "patience": 12,
}


def _build_model(hp: dict) -> CohesinOccupancyInsulation:
    return CohesinOccupancyInsulation(
        scales=tuple(hp["scales"]), wmax=hp["wmax"],
        use_cohesin=hp["use_cohesin"], use_accessibility=hp["use_accessibility"],
        use_cohesin_grad=hp["use_cohesin_grad"], barrier_form=hp.get("barrier_form", "gate"),
        readout=hp.get("readout", "exp"), n_channels=17)


def train_with_data(loco, target: str, seed: int, out_root: Path, hp: dict,
                    debug: int | None = None) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    t0 = time.time()
    model = _build_model(hp).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    recon_w, dev_w = hp["recon_w"], hp["dev_w"]
    max_epochs = hp["max_epochs"] if debug is None else 4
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

    if best_state is None:  # never improved past init; keep current state
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test = _eval_split(model, loco.test, device)

    run = f"coi_{hp['variant']}_{target}_seed{seed}"
    wdir = out_root / "weights" / run
    wdir.mkdir(parents=True, exist_ok=True)
    ckpt = wdir / "best.pt"
    torch.save(best_state, ckpt)
    h = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    cfg = {"variant": hp["variant"], "target": target, "seed": seed,
           "hp": {k: (list(v) if isinstance(v, tuple) else v) for k, v in hp.items()},
           "n_params": model.count_parameters(), "best_epoch": best_epoch,
           "val_deviation": round(float(best_val), 5),
           "test_deviation_raw": round(float(test["deviation"]), 5),
           "n_test": int(test["y"].size), "ckpt_sha256": h,
           "readable_params": model.readable_params(),
           "train_seconds": round(time.time() - t0, 1)}
    (wdir / "config.json").write_text(json.dumps(cfg, indent=2))

    pdir = out_root / "results" / "coi" / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez(pdir / f"{run}_test.npz", y_hat=test["y_hat"], y=test["y"], m0_y=test["m0_y"],
             delta_hat=test["y_hat"] - test["m0_y"], chrom=test["chrom"], pos=test["pos"],
             cell=np.full(test["y"].size, -1, np.int64))
    print(f"[{run}] params={cfg['n_params']} best_epoch={best_epoch} val_dev={best_val:.4f} "
          f"test_dev_raw={test['deviation']:.4f} {cfg['train_seconds']}s sha={h[:12]}", flush=True)
    return cfg


def train_one(target: str, seed: int, out_root: Path, hp: dict, debug: int | None = None) -> dict:
    loco = build_loco_data(target, clip=hp.get("clip", 5.0), debug_max_per_chrom=debug)
    return train_with_data(loco, target, seed, out_root, hp, debug=debug)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=CELL_KEYS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variant", default="coi_base")
    ap.add_argument("--debug", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT))
    ap.add_argument("--use_cohesin", type=lambda s: s.lower() == "true", default=None)
    ap.add_argument("--use_accessibility", type=lambda s: s.lower() == "true", default=None)
    ap.add_argument("--use_cohesin_grad", type=lambda s: s.lower() == "true", default=None)
    ap.add_argument("--scales", default=None, help="comma-separated odd ints, e.g. 1,7,21")
    ap.add_argument("--barrier_form", default=None, choices=["gate", "addint"])
    ap.add_argument("--readout", default=None, choices=["exp", "loglinear"])
    ap.add_argument("--wmax", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--dev_w", type=float, default=None)
    args = ap.parse_args()
    hp = dict(DEFAULT_HP); hp["variant"] = args.variant
    for k in ("use_cohesin", "use_accessibility", "use_cohesin_grad", "barrier_form", "readout", "wmax", "lr", "dev_w"):
        v = getattr(args, k)
        if v is not None:
            hp[k] = v
    if args.scales is not None:
        hp["scales"] = tuple(int(s) for s in args.scales.split(","))
    train_one(args.target, args.seed, Path(args.out), hp, debug=args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
