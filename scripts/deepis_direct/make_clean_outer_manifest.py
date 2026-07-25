#!/usr/bin/env python3
"""Create the frozen clean full-autosome outer-fold training manifest.

This is a retrospective, outcome-unselected *full OOF* evaluation under the
frozen reference CNN recipe.  It does not turn prior model development into a
prospective blind study; that limitation remains explicit.  Unlike the legacy
CV search, every autosome (including chr8) appears in exactly one outer test
fold and each fold chooses a validation chromosome from its outer-training set.
"""
from __future__ import annotations

import os

import csv
import json
import shlex
from pathlib import Path


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
OUT = ROOT / "results/deepis_direct/clean_outer_cv/job_manifest.tsv"
CELLS = ("h1hesc", "gm12878", "imr90", "k562")
SEEDS = (42, 13, 99)
GRCH38_AUTOSOME_BP = (
    248_956_422, 242_193_529, 198_295_559, 190_214_555, 181_538_259,
    170_805_979, 159_345_973, 145_138_636, 138_394_717, 133_797_422,
    135_086_622, 133_275_309, 114_364_328, 107_043_718, 101_991_189,
    90_338_345, 83_257_441, 80_373_285, 58_617_616, 64_444_167,
    46_709_983, 50_818_468,
)

# Outcome-agnostic groups made by greedy longest-processing-time assignment of
# GRCh38 autosome lengths to five bins. This balances physical test coverage
# (~557-597 Mb/fold) without reading any model outcome. IDs are chr1..22 -> 0..21.
FOLDS = {
    # Validation uses one unique mid-sized chr13-17 chromosome outside that
    # fold's test set; the mapping is fixed here before clean outcomes exist.
    0: {"test": (0, 10, 14, 19, 20), "val": (13,)},
    1: {"test": (1, 8, 13, 18, 21), "val": (14,)},
    2: {"test": (2, 7, 9, 16), "val": (15,)},
    3: {"test": (3, 6, 11, 17), "val": (12,)},
    4: {"test": (4, 5, 12, 15), "val": (16,)},
}


def validate_design() -> None:
    coverage = []
    validation = []
    physical_bp = []
    for fold, split in FOLDS.items():
        if set(split["test"]) & set(split["val"]):
            raise ValueError(f"fold {fold}: outer test overlaps validation")
        coverage.extend(split["test"])
        validation.extend(split["val"])
        physical_bp.append(sum(GRCH38_AUTOSOME_BP[index] for index in split["test"]))
    if sorted(coverage) != list(range(22)):
        raise ValueError(f"outer test folds must partition 22 autosomes: {coverage}")
    if len(set(validation)) != len(FOLDS):
        raise ValueError(f"validation chromosomes must be unique across folds: {validation}")
    if max(physical_bp) - min(physical_bp) > 50_000_000:
        raise ValueError(f"outer physical coverage is unexpectedly imbalanced: {physical_bp}")


def expected_status(out_dir: Path, split: dict) -> str:
    summary_path = out_dir / "summary.json"
    if not summary_path.exists():
        return "pending"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        dc = summary["data_config"]
        valid = (
            dc.get("input_scaling") == "train_robust"
            and dc.get("input_source") == "h5_float32"
            and dc.get("val_chroms") == list(split["val"])
            and dc.get("test_chroms") == list(split["test"])
            and summary.get("input_standardizer") is not None
            and summary.get("run_provenance", {}).get("source_sha256")
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return "invalid_existing"
    return "done" if valid else "invalid_existing"


def command(cell: str, seed: int, fold: int, split: dict) -> list[str]:
    tag = f"CLEAN_OOF_F{fold}_{cell}"
    return [
        "python3", "-m", "src.deepis_direct.train",
        "--cells", cell,
        "--seed", str(seed),
        "--variant", "win1m",
        "--coarse-half-kb", "700",
        "--lr", "3e-4",
        "--dropout", "0.3",
        "--weight-decay", "1e-3",
        "--width", "128",
        "--patience", "12",
        "--input-scaling", "train_robust",
        "--input-source", "h5_float32",
        "--val-chroms", *map(str, split["val"]),
        "--test-chroms", *map(str, split["test"]),
        "--tag", tag,
    ]


def main() -> int:
    validate_design()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    job_id = 0
    for fold, split in FOLDS.items():
        for cell in CELLS:
            for seed in SEEDS:
                job_id += 1
                tag = f"CLEAN_OOF_F{fold}_{cell}"
                out_dir = ROOT / f"results/deepis_direct/{tag}_seed{seed}"
                cmd = command(cell, seed, fold, split)
                rows.append({
                    "job_id": f"{job_id:03d}",
                    "fold": fold,
                    "cell": cell,
                    "seed": seed,
                    "val_chroms": ",".join(map(str, split["val"])),
                    "test_chroms": ",".join(map(str, split["test"])),
                    "out_dir": str(out_dir.relative_to(ROOT)),
                    "status": expected_status(out_dir, split),
                    "command": shlex.join(cmd),
                })
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    counts = {status: sum(row["status"] == status for row in rows)
              for status in sorted({row["status"] for row in rows})}
    print(f"wrote {OUT} rows={len(rows)} status={counts}")
    print("design=retrospective full-OOF; not prospective blind validation")
    return 1 if counts.get("invalid_existing", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
