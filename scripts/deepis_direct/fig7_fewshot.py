#!/usr/bin/env python3
"""Fig7 7E — cross-cell few-shot recovery (the '1% of labels recovers a source
model to the target cell's own level' experiment).

For every target cell B we train three things on B's clean 5-fold outer-CV split
(identical fold geometry, val/test chromosomes, window and hyper-parameters as
the frozen CLEAN_OOF reference), and read out raw pooled OOF Pearson:

  * FINETUNE  : warm-start from a SOURCE cell A checkpoint
                (CLEAN_OOF_F{f}_{A}_seed{s}/best.pt, --init-from) and fine-tune on
                a fraction k of B's own train loci.
  * SCRATCH   : random init, train on the SAME fraction k of B's train loci
                (aligned-budget baseline -- the dominance test: does A->B warm
                start beat training B from scratch at equal label budget?).
  * (reference, NOT retrained here) zero-shot transfer  = off-diagonal of
    results/deepis_direct/fig7_transfer/transfer_matrix_choiceB.json (budget 0);
    within-cell upper bound = its diagonal (budget 100%).

Source A per target B = the cell with the highest ZERO-SHOT transfer into B
(read from the transfer matrix -- selected by zero-shot skill, never by the
few-shot outcome). --sources all overrides this to run every non-self source.

Budgets, folds, seeds, target cells, arms and sources are all configurable so the
campaign can be launched lean (headline 1% first) and extended. Every run writes
best.pt / history.json / summary.json / test_predictions.npz into a UNIQUE dir
so nothing is ever overwritten and the job is fully resumable (a run whose
summary.json exists is skipped).

Usage
-----
    PYTHONPATH="$EPIINSULA_ROOT" python3 scripts/deepis_direct/fig7_fewshot.py            # dry-run plan
    PYTHONPATH="$EPIINSULA_ROOT" python3 scripts/deepis_direct/fig7_fewshot.py \
        --budgets 0.01 --workers 2 --execute                                  # lean 1% headline
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
from scripts.deepis_direct.make_clean_outer_manifest import CELLS, FOLDS, SEEDS  # noqa: E402

RES = ROOT / "results/deepis_direct"
LOG_DIR = ROOT / "logs/fig7_fewshot"
PROGRESS = LOG_DIR / "PROGRESS.tsv"
TRANSFER = RES / "fig7_transfer/transfer_matrix_choiceB.json"
_lock = threading.Lock()

# Same reference protocol as CLEAN_OOF / the input ablation (verbatim), so a
# fine-tuned / from-scratch model is directly comparable to the within-cell model.
REF_FLAGS = [
    "--variant", "win1m",
    "--coarse-half-kb", "700",
    "--lr", "3e-4",
    "--dropout", "0.3",
    "--weight-decay", "1e-3",
    "--width", "128",
    "--patience", "12",
    "--input-scaling", "train_robust",
    "--input-source", "h5_float32",
]


def best_zero_shot_source() -> dict:
    """target -> source cell with the highest zero-shot transfer into it."""
    m = json.loads(TRANSFER.read_text())["matrix_rows_source_cols_target"]
    best = {}
    for tgt in CELLS:
        cand = [(src, m[src][tgt]["pearson_mean"]) for src in CELLS if src != tgt]
        best[tgt] = max(cand, key=lambda kv: kv[1])[0]
    return best


def budget_token(k: float) -> str:
    return f"{k*100:g}".replace(".", "p")  # 0.01 -> '1', 0.005 -> '0p5', 0.25 -> '25'


def ft_tag(src: str, tgt: str, k: float, fold: int) -> str:
    return f"FS_ft_{src}2{tgt}_k{budget_token(k)}_F{fold}"


def sc_tag(tgt: str, k: float, fold: int) -> str:
    return f"FS_scratch_{tgt}_k{budget_token(k)}_F{fold}"


def run_dir(tag: str, seed: int) -> Path:
    return RES / f"{tag}_seed{seed}"


def is_done(tag: str, seed: int) -> bool:
    return (run_dir(tag, seed) / "summary.json").exists()


def build_finetune_cmd(src: str, tgt: str, k: float, fold: int, seed: int) -> list[str]:
    split = FOLDS[fold]
    src_ckpt = RES / f"CLEAN_OOF_F{fold}_{src}_seed{seed}/best.pt"
    return [
        sys.executable, "-m", "src.deepis_direct.train",
        "--cells", tgt, "--seed", str(seed), *REF_FLAGS,
        "--val-chroms", *[str(c) for c in split["val"]],
        "--test-chroms", *[str(c) for c in split["test"]],
        "--train-frac", repr(k),
        "--init-from", str(src_ckpt),
        "--tag", ft_tag(src, tgt, k, fold),
    ]


def build_scratch_cmd(tgt: str, k: float, fold: int, seed: int) -> list[str]:
    split = FOLDS[fold]
    return [
        sys.executable, "-m", "src.deepis_direct.train",
        "--cells", tgt, "--seed", str(seed), *REF_FLAGS,
        "--val-chroms", *[str(c) for c in split["val"]],
        "--test-chroms", *[str(c) for c in split["test"]],
        "--train-frac", repr(k),
        "--tag", sc_tag(tgt, k, fold),
    ]


def enumerate_jobs(targets, budgets, seeds, arms, sources_mode):
    """Yield (tag, cmd, seed) tuples for every not-yet-done run."""
    best_src = best_zero_shot_source()
    jobs = []
    for seed in seeds:
        for tgt in targets:
            for k in budgets:
                for fold in sorted(FOLDS):
                    if "scratch" in arms:
                        tag = sc_tag(tgt, k, fold)
                        if not is_done(tag, seed):
                            jobs.append((tag, build_scratch_cmd(tgt, k, fold, seed), seed))
                    if "finetune" in arms:
                        srcs = ([c for c in CELLS if c != tgt]
                                if sources_mode == "all" else [best_src[tgt]])
                        for src in srcs:
                            tag = ft_tag(src, tgt, k, fold)
                            if not is_done(tag, seed):
                                jobs.append((tag, build_finetune_cmd(src, tgt, k, fold, seed), seed))
    return jobs


def run_one(job, idx: int, total: int):
    tag, cmd, seed = job
    log_file = LOG_DIR / f"{tag}_seed{seed}.log"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env.setdefault("OMP_NUM_THREADS", "3")
    env.setdefault("MKL_NUM_THREADS", "3")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    t0 = time.time()
    with _lock:
        print(f"[start {idx}/{total}] {datetime.now(timezone.utc).isoformat()} {tag} seed{seed}",
              flush=True)
    with open(log_file, "w") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
    ok = is_done(tag, seed) and rc == 0
    dt = time.time() - t0
    with _lock:
        with open(PROGRESS, "a") as ph:
            ph.write(f"{datetime.now(timezone.utc).isoformat()}\t{tag}\t{seed}\t"
                     f"{'done' if ok else 'FAIL'}\t{dt:.0f}s\n")
        print(f"[{'done' if ok else 'FAIL'} {idx}/{total}] {tag} seed{seed} ({dt:.0f}s, rc={rc})",
              flush=True)
    return (tag, seed, ok, rc)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--targets", nargs="+", default=list(CELLS), choices=list(CELLS))
    p.add_argument("--budgets", type=float, nargs="+", default=[0.01],
                   help="target train fractions, e.g. 0.005 0.01 0.05 0.25")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--arms", nargs="+", default=["finetune", "scratch"],
                   choices=["finetune", "scratch"])
    p.add_argument("--sources", choices=["best", "all"], default="best",
                   help="finetune source(s): best zero-shot source per target, or all non-self")
    p.add_argument("--workers", type=int, default=2,
                   help="concurrent runs; each is the full EpiInsula CNN (~4.3 GiB). 2 is "
                        "safe alongside a 4-worker input ablation on the 32 GiB card")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    jobs = enumerate_jobs(args.targets, args.budgets, args.seeds, args.arms, args.sources)
    best_src = best_zero_shot_source()

    print("=" * 74)
    print("FIG7 7E  cross-cell few-shot recovery  (init-from warm start vs scratch)")
    print("=" * 74)
    print(f"targets      : {args.targets}")
    print(f"best sources : {best_src}")
    print(f"budgets      : {[f'{k*100:g}%' for k in args.budgets]}")
    print(f"arms/sources : {args.arms} / {args.sources}")
    print(f"seeds        : {args.seeds}")
    print(f"to run now   : {len(jobs)}")
    print("=" * 74, flush=True)

    if not args.execute:
        print("DRY-RUN: nothing launched. Re-run with --execute. First commands:")
        for tag, cmd, seed in jobs[:4]:
            print("  " + " ".join(cmd))
        return 0

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, j, i + 1, len(jobs)): j for i, j in enumerate(jobs)}
        for f in as_completed(futs):
            results.append(f.result())
    fails = [r for r in results if not r[2]]
    print("=" * 74)
    print(f"[FEWSHOT DONE] {datetime.now(timezone.utc).isoformat()} "
          f"ok={len(results) - len(fails)}/{len(results)}")
    for tag, seed, ok, rc in fails:
        print(f"  FAIL {tag} seed{seed} rc={rc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
