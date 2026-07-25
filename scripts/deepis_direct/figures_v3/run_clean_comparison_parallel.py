#!/usr/bin/env python3
"""Parallel driver for the clean comparison-architecture benchmark (3 seeds).

Reuses ``run_clean_comparison_queue.build_command`` VERBATIM, so every launched
training command is byte-identical to the already-completed seed42 runs; this
driver only changes the *scheduling* (bounded concurrent pool) not the protocol.

* Covers seeds {42, 13, 99} x backbones {ct_tadb, epitadformer, mlp, simplecnn,
  rnn} x 5 folds x 4 cells.
* Resumable: any (backbone, fold, cell, seed) whose ``summary.json`` exists is
  skipped, so it can be relaunched safely and coexists with already-finished
  runs.
* Robust: a single failed run is logged and reported at the end; it does NOT
  abort the rest of the batch (unlike the serial queue's fail-fast).
* Writes per-run logs to ``logs/clean_comparison/{tag}_seed{seed}.log`` and a
  concurrency-safe ``logs/clean_comparison/PROGRESS_PARALLEL.tsv``.

The tree arms (preciseTAD / pTADS) and classical ML (Ridge/XGBoost) are produced
by separate scripts and are NOT touched here.

Usage
-----
    PYTHONPATH="$EPIINSULA_ROOT" python3 \
        scripts/deepis_direct/figures_v3/run_clean_comparison_parallel.py            # dry-run plan
    PYTHONPATH="$EPIINSULA_ROOT" python3 \
        scripts/deepis_direct/figures_v3/run_clean_comparison_parallel.py --workers 4 --execute
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT))

# Reuse the frozen command builder + config from the serial queue so the
# parallel driver can never drift from the clean OOF protocol.
from scripts.deepis_direct.figures_v3.run_clean_comparison_queue import (  # noqa: E402
    build_command,
    resolve_backbones,
    run_dir,
    run_tag,
    CELLS,
    FOLDS,
)

SEEDS_DEFAULT = [42, 13, 99]
LOG_DIR = ROOT / "logs/clean_comparison"
PROGRESS = LOG_DIR / "PROGRESS_PARALLEL.tsv"
_lock = threading.Lock()

# --- GPU-memory-aware admission -------------------------------------------
# Measured footprint on this 32 GiB card: the ``rnn`` backbone (BPTT over the
# 1400-bin coarse window at batch 256) holds ~7.1 GiB per run, while the
# CNN/MLP/transformer arms hold ~2 GiB. With a fixed worker count, several
# concurrent RNN runs exhaust the card and OOM (observed at 8 workers). This
# gate admits each run by a per-backbone GiB weight so the summed footprint of
# concurrently-resident runs stays under budget: rnn -> max 4 concurrent, the
# light arms -> up to the worker cap. It changes ONLY scheduling; it never
# touches ``build_command`` or the training protocol, so every launched command
# stays byte-identical to the seed42 clean runs.
GPU_BUDGET_GIB = float(os.environ.get("CMP_GPU_BUDGET_GIB", "30.0"))
# Measured rnn peak is ~7.9 GiB *per run* (training BPTT ~7.86 GiB AND a
# transient ~5.9 GiB spike at the eval forward). 4 concurrent (4x7.9=31.6) does
# NOT fit the 31.36 GiB card and OOMs at the eval step, so weight 8.5 caps rnn
# at 3 concurrent (3x8.5=25.5<=30, 4x8.5=34>30 -> blocked); 3 rnn resident
# ~23.7 GiB leaves ~7.7 GiB headroom for the eval spike.
GPU_WEIGHT_GIB = {"rnn": 8.5}
GPU_WEIGHT_DEFAULT = 3.0
_gpu_cond = threading.Condition()
_gpu_used = 0.0


def gpu_weight(backbone: str) -> float:
    return GPU_WEIGHT_GIB.get(backbone, GPU_WEIGHT_DEFAULT)


def gpu_acquire(weight: float) -> None:
    global _gpu_used
    with _gpu_cond:
        # The ``_gpu_used == 0`` escape hatch lets a single run heavier than the
        # whole budget still proceed instead of deadlocking (here max weight
        # 7.4 < budget 30, so it never triggers, but it keeps the gate safe if
        # weights/budget are retuned).
        while _gpu_used > 0 and _gpu_used + weight > GPU_BUDGET_GIB:
            _gpu_cond.wait()
        _gpu_used += weight


def gpu_release(weight: float) -> None:
    global _gpu_used
    with _gpu_cond:
        _gpu_used -= weight
        _gpu_cond.notify_all()


def is_done(bb: str, fold: int, cell: str, seed: int) -> bool:
    return (run_dir(bb, fold, cell, seed) / "summary.json").exists()


def enumerate_todo(backbones: list[str], seeds: list[int]):
    todo = []
    for seed in seeds:
        for bb in backbones:
            for fold in sorted(FOLDS):
                for cell in CELLS:
                    if not is_done(bb, fold, cell, seed):
                        todo.append((bb, fold, cell, seed))
    # Front-load the light arms (run 8-wide) and defer the memory-heavy rnn arm
    # to the end (gate-limited to ~4-wide), so the GPU stays well utilised in
    # each phase instead of stalling light work behind an early rnn burst.
    # Stable sort keeps seed/backbone/fold/cell order within each weight class.
    todo.sort(key=lambda job: gpu_weight(job[0]))
    return todo


def run_one(job, idx: int, total: int):
    bb, fold, cell, seed = job
    tag = run_tag(bb, fold, cell)
    log_file = LOG_DIR / f"{tag}_seed{seed}.log"
    cmd = build_command(bb, fold, cell, seed)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    weight = gpu_weight(bb)
    t0 = time.time()
    with _lock:
        print(f"[start {idx}/{total}] {datetime.now(timezone.utc).isoformat()} "
              f"{tag} seed{seed} (gpu_w={weight})", flush=True)
    gpu_acquire(weight)
    try:
        with open(log_file, "w") as fh:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=fh,
                                stderr=subprocess.STDOUT, env=env).returncode
    finally:
        gpu_release(weight)
    ok = is_done(bb, fold, cell, seed) and rc == 0
    dt = time.time() - t0
    with _lock:
        with open(PROGRESS, "a") as ph:
            ph.write(f"{datetime.now(timezone.utc).isoformat()}\t{tag}\t{seed}\t"
                     f"{'done' if ok else 'FAIL'}\t{dt:.0f}s\n")
        print(f"[{'done' if ok else 'FAIL'} {idx}/{total}] {tag} seed{seed} "
              f"({dt:.0f}s, rc={rc})", flush=True)
    return (tag, seed, ok, rc)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4,
                   help="max concurrent training runs on the single GPU")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS_DEFAULT)
    p.add_argument("--execute", action="store_true",
                   help="actually launch training (default: dry-run plan only)")
    args = p.parse_args()

    impl, missing = resolve_backbones()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    todo = enumerate_todo(impl, args.seeds)
    total = len(todo)

    print("=" * 74)
    print("PARALLEL CLEAN COMPARISON BENCHMARK (3-seed)")
    print("=" * 74)
    print(f"backbones : {impl}  (missing: {missing})")
    print(f"seeds     : {args.seeds}")
    print(f"workers   : {args.workers}")
    print(f"todo runs : {total}")
    for seed in args.seeds:
        n = sum(1 for j in todo if j[3] == seed)
        print(f"    seed{seed}: {n} to run")
    print("=" * 74, flush=True)

    if not args.execute:
        print("DRY-RUN: nothing launched. Re-run with --execute.")
        print("First pending commands:")
        for j in todo[:6]:
            print("  " + " ".join(build_command(*j)))
        return 0

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, j, i + 1, total): j
                for i, j in enumerate(todo)}
        for f in as_completed(futs):
            results.append(f.result())

    fails = [r for r in results if not r[2]]
    print("=" * 74)
    print(f"[PARALLEL DONE] {datetime.now(timezone.utc).isoformat()} "
          f"ok={len(results) - len(fails)}/{len(results)}")
    if fails:
        print("FAILURES (rerun this script to retry; summary.json-complete runs skip):")
        for tag, seed, ok, rc in fails:
            print(f"  FAIL {tag} seed{seed} rc={rc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
