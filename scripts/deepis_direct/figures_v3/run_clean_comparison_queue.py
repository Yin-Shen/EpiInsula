#!/usr/bin/env python3
"""Clean comparison-architecture training queue (PREPARED, not auto-run).

Trains the published-method same-input reimplementations
(Epiphany / deepTAD / CT-TADB / EpiTADformer) over the IDENTICAL clean
cross-validation fold definitions, cells, input scaling, window, loss and
optimizer used for the reference CNN's clean out-of-fold evidence, so every
comparison arm is directly stackable against the reference CNN on the same
loci under the same protocol.

WHY THIS SCRIPT EXISTS
----------------------
The reference CNN clean evidence is 5 folds x 4 cells x 3 seeds of
``src.deepis_direct.train`` (tags ``CLEAN_OOF_F{fold}_{cell}_seed{seed}``). To
compare a published architecture fairly we must reuse:

* the SAME fold split (val / test chromosomes per fold),
* the SAME cells,
* the SAME input scaling (``train_robust``), window (``+/-700 kb``, win1m
  variant cropped to 1400 bins) and 6 epigenomic tracks,
* the SAME loss (Huber + 0.3*(1 - batch Pearson)), optimizer, batch size,
  epochs and early-stopping patience,

and only swap the model backbone. ``scripts/deepis_direct/train_backbone.py``
does exactly that: it reuses ``train.py``'s loop / loss / evaluation verbatim
and only replaces the instantiated model, selected by ``--backbone``.

FOLD DEFINITIONS
----------------
Imported directly from ``scripts.deepis_direct.make_clean_outer_manifest`` so
this queue can never drift from the frozen cross-validation split. The
integer chromosome indices are 0-based autosome indices (index i -> chr(i+1)),
matching ``train_backbone.py``'s ``--val-chroms/--test-chroms`` convention
(e.g. index 7 -> chr8, index 9 -> chr10). chrX / chrY are excluded by the data
pipeline in custom-split mode.

WHAT IT DOES / DOES NOT DO
--------------------------
* Prints (``--dry-run``, the default) or runs (``--execute``) one
  ``train_backbone.py`` invocation per (backbone, fold, cell) at ``--seed``.
* Resumable: any tuple whose ``summary.json`` already exists is skipped.
* Does NOT touch, read, or overwrite any ``CLEAN_OOF_*`` reference-CNN run,
  any ``clean_outer_baselines`` artifact, or any frozen release manifest. It
  writes only to new ``results/deepis_direct/{TAG_PREFIX}_{bb}_F{fold}_{cell}_seed{seed}``
  directories and per-run logs under ``logs/clean_comparison/``.
* Does NOT start a GPU job on import. Running the training requires the
  explicit ``--execute`` flag (default is a dry-run that only prints the plan
  and the run/time estimate).

BACKBONE REGISTRY
-----------------
All five arms below are registered in ``src.deepis_direct.tad_method_baselines``
and exposed through ``backbones.BACKBONES``; the queue validates every requested
backbone against that live registry and reports any unknown arm as
SKIPPED-UNIMPLEMENTED rather than silently dropping it.

Usage
-----
    # dry run: print the plan + estimate, start nothing (default)
    PYTHONPATH="$EPIINSULA_ROOT" \
        python3 scripts/deepis_direct/figures_v3/run_clean_comparison_queue.py

    # actually train (single GPU, serial), skipping finished tuples
    PYTHONPATH="$EPIINSULA_ROOT" \
        python3 scripts/deepis_direct/figures_v3/run_clean_comparison_queue.py --execute
"""
from __future__ import annotations

import os

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT))

# Frozen clean OOF fold split + cell set -- single source of truth so this
# queue can never diverge from the reference-CNN clean evidence.
from scripts.deepis_direct.make_clean_outer_manifest import CELLS, FOLDS  # noqa: E402
# Live backbone registry -- to validate which requested arms are implemented.
from src.deepis_direct.backbones import BACKBONES  # noqa: E402

# Comparison arms for the clean 3-seed benchmark. Epiphany and deepTAD are
# EXCLUDED by an explicit, result-independent scope rule (documented in the
# methods): Epiphany's native output is a Hi-C contact map, not a direct 1-D
# insulation/boundary prediction, so it is a different-task model; deepTAD's
# published stem operates on a 10x10 Hi-C sub-matrix and our forced 1-D
# adaptation is not a faithful reproduction. The retained arms are the two
# same-input published deep TAD-boundary methods (ct_tadb, epitadformer) plus
# three generic deep-learning baselines that share the exact stem/head skeleton:
# a multilayer perceptron (mlp), a vanilla non-dilated/non-residual CNN
# (simplecnn), and a vanilla Elman RNN (rnn). Tree methods (pTADS, preciseTAD)
# and classical ML (Ridge/XGBoost/RF/kNN) are produced by separate scripts.
# The manuscript reports EpiInsula plus seven controls and does not include the
# RNN or EpiTADformer arms, which remain runnable here for the record; set
# CMP_EXCLUDE_BACKBONES="rnn" to skip it. Default (no env) keeps all five arms
# so the protocol is unchanged for the record.
import os as _os  # noqa: E402
_ALL_BACKBONES = ("ct_tadb", "epitadformer", "mlp", "simplecnn", "rnn")
_EXCLUDED = {b for b in _os.environ.get("CMP_EXCLUDE_BACKBONES", "").split() if b}
REQUESTED_BACKBONES = tuple(b for b in _ALL_BACKBONES if b not in _EXCLUDED)

# Per-arm training dropout. All retained arms use 0.3 (matches the reference CNN
# and the same-input reimplementation defaults). Any arm absent here falls back
# to 0.3.
DROPOUT_BY_BACKBONE = {
    "ct_tadb": 0.3,
    "epitadformer": 0.3,
    "mlp": 0.3,
    "simplecnn": 0.3,
    "rnn": 0.3,
}

# Grounded per-arm single-run wall-time estimate (minutes), from prior seed42
# runs on this machine (ct_tadb ~6.7; epitadformer transformer-class ~9). The
# three generic DL baselines are estimated from their old-split DB_* runs
# (mlp fast, simplecnn shallow-conv, rnn recurrent = slowest). Estimate only.
EST_MIN_BY_BACKBONE = {
    "ct_tadb": 7.0,
    "epitadformer": 9.0,
    "mlp": 4.0,
    "simplecnn": 5.0,
    "rnn": 12.0,
}

TAG_PREFIX = "CMP"  # internal run-dir tag prefix only; never a manuscript label.

# Fixed protocol shared with the reference CNN clean OOF runs.
PROTOCOL = dict(
    variant="win1m",
    coarse_half_kb=700,
    input_scaling="train_robust",
    input_source="h5_float32",
    lr=3e-4,
    weight_decay=1e-3,
    pearson_weight=0.3,
    batch_size=256,
    max_epochs=60,
    patience=12,
    loss="huber_corr",
)


def run_tag(backbone: str, fold: int, cell: str) -> str:
    return f"{TAG_PREFIX}_{backbone}_F{fold}_{cell}"


def run_dir(backbone: str, fold: int, cell: str, seed: int) -> Path:
    return ROOT / "results/deepis_direct" / f"{run_tag(backbone, fold, cell)}_seed{seed}"


def build_command(backbone: str, fold: int, cell: str, seed: int) -> list[str]:
    split = FOLDS[fold]
    val_chroms = [str(c) for c in split["val"]]
    test_chroms = [str(c) for c in split["test"]]
    dropout = DROPOUT_BY_BACKBONE.get(backbone, 0.3)
    cmd = [
        sys.executable, "scripts/deepis_direct/train_backbone.py",
        "--backbone", backbone,
        "--cells", cell,
        "--seed", str(seed),
        "--variant", PROTOCOL["variant"],
        "--coarse-half-kb", str(PROTOCOL["coarse_half_kb"]),
        "--input-scaling", PROTOCOL["input_scaling"],
        "--input-source", PROTOCOL["input_source"],
        "--lr", str(PROTOCOL["lr"]),
        "--weight-decay", str(PROTOCOL["weight_decay"]),
        "--pearson-weight", str(PROTOCOL["pearson_weight"]),
        "--dropout", str(dropout),
        "--batch-size", str(PROTOCOL["batch_size"]),
        "--max-epochs", str(PROTOCOL["max_epochs"]),
        "--patience", str(PROTOCOL["patience"]),
        "--loss", PROTOCOL["loss"],
        "--val-chroms", *val_chroms,
        "--test-chroms", *test_chroms,
        "--tag", run_tag(backbone, fold, cell),
    ]
    return cmd


def resolve_backbones() -> tuple[list[str], list[str]]:
    """Split requested arms into (implemented, missing) against the live registry."""
    implemented = [bb for bb in REQUESTED_BACKBONES if bb in BACKBONES]
    missing = [bb for bb in REQUESTED_BACKBONES if bb not in BACKBONES]
    return implemented, missing


def enumerate_jobs(backbones: list[str], seed: int):
    for bb in backbones:
        for fold in sorted(FOLDS):
            for cell in CELLS:
                yield bb, fold, cell, seed


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42,
                   help="single seed for the comparison sweep (default 42, "
                        "matching the reference CNN seed42 clean OOF arm)")
    p.add_argument("--execute", action="store_true",
                   help="actually launch training serially (default: dry-run plan only)")
    args = p.parse_args()

    implemented, missing = resolve_backbones()

    print("=" * 74)
    print("CLEAN COMPARISON-ARCHITECTURE QUEUE (prepared)")
    print("=" * 74)
    print(f"requested arms : {', '.join(REQUESTED_BACKBONES)}")
    print(f"implemented    : {', '.join(implemented) if implemented else '(none)'}")
    if missing:
        for bb in missing:
            print(f"  SKIPPED-UNIMPLEMENTED: '{bb}' is not in backbones.BACKBONES; "
                  f"add it to src/deepis_direct/tad_method_baselines.py before it can run")
    print(f"cells          : {', '.join(CELLS)}")
    print(f"folds          : {sorted(FOLDS)} (val/test per fold, same as clean OOF)")
    for fold in sorted(FOLDS):
        s = FOLDS[fold]
        print(f"    F{fold}: val={list(s['val'])} test={list(s['test'])}")
    print(f"seed           : {args.seed}")
    print(f"protocol       : {PROTOCOL}")
    print("-" * 74)

    jobs = list(enumerate_jobs(implemented, args.seed))
    n_missing_runs = len(missing) * len(FOLDS) * len(CELLS)

    est_min = 0.0
    todo, done = [], []
    for bb, fold, cell, seed in jobs:
        if (run_dir(bb, fold, cell, seed) / "summary.json").exists():
            done.append((bb, fold, cell, seed))
        else:
            todo.append((bb, fold, cell, seed))
            est_min += EST_MIN_BY_BACKBONE.get(bb, 9.0)

    print(f"planned runs (implemented arms): {len(jobs)} "
          f"= {len(implemented)} arch x {len(FOLDS)} folds x {len(CELLS)} cells x 1 seed")
    print(f"  already complete (resumable skip): {len(done)}")
    print(f"  to run now                       : {len(todo)}")
    print(f"  estimated wall time (serial, 1 GPU): {est_min/60:.1f} GPU-hours "
          f"(~{est_min:.0f} min)")
    if missing:
        print(f"pending unimplemented arms would add: "
              f"{n_missing_runs} runs "
              f"({len(missing)} arch x {len(FOLDS)} x {len(CELLS)}) once added")
        full = len(jobs) + n_missing_runs
        print(f"full 4-arch target once EpiTADformer exists: {full} runs")
    print("-" * 74)

    if not args.execute:
        print("DRY-RUN: nothing launched. Re-run with --execute to train.\n")
        print("Sample command for the first pending tuple:")
        if todo:
            bb, fold, cell, seed = todo[0]
            print("  " + " ".join(build_command(bb, fold, cell, seed)))
        return 0

    log_dir = ROOT / "logs/clean_comparison"
    log_dir.mkdir(parents=True, exist_ok=True)
    progress = log_dir / "PROGRESS.tsv"
    for i, (bb, fold, cell, seed) in enumerate(todo, 1):
        cmd = build_command(bb, fold, cell, seed)
        tag = run_tag(bb, fold, cell)
        log_file = log_dir / f"{tag}_seed{seed}.log"
        stamp = datetime.now(timezone.utc).isoformat()
        print(f"[run {i}/{len(todo)}] {stamp} {tag} seed{seed}", flush=True)
        t0 = time.time()
        with open(log_file, "w") as fh:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        ok = (run_dir(bb, fold, cell, seed) / "summary.json").exists() and rc == 0
        with open(progress, "a") as ph:
            ph.write(f"{datetime.now(timezone.utc).isoformat()}\t{tag}\t{seed}\t"
                     f"{'done' if ok else 'FAIL'}\t{time.time()-t0:.0f}s\n")
        if not ok:
            print(f"[FAIL] {tag} seed{seed} (rc={rc}); see {log_file}", flush=True)
            return 1
    print(f"[clean-comparison] DONE {datetime.now(timezone.utc).isoformat()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
