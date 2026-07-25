#!/usr/bin/env python3
"""Create the outcome-blind 5-fold × 4-cell clean shallow-baseline manifest."""
from __future__ import annotations

import os

import csv
import json
from pathlib import Path
import shlex

from scripts.deepis_direct.make_clean_outer_manifest import CELLS, FOLDS


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
OUT = ROOT / "results/deepis_direct/clean_outer_baselines/job_manifest.tsv"


def expected_status(out_dir: Path, cell: str, split: dict) -> str:
    summary_path = out_dir / f"{cell}.json"
    reproduction_path = out_dir / f"{cell}_reproduction_check.json"
    if not summary_path.exists() and not reproduction_path.exists():
        return "pending"
    if not summary_path.exists() or not reproduction_path.exists():
        return "invalid_existing"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        reproduction = json.loads(reproduction_path.read_text(encoding="utf-8"))
        dc = summary["data_config"]
        artifacts = summary["artifacts"]
        valid = (
            summary.get("cell") == cell
            and dc.get("input_scaling") == "train_robust"
            and dc.get("input_source") == "h5_float32"
            and dc.get("val_chroms") == list(split["val"])
            and dc.get("test_chroms") == list(split["test"])
            and summary.get("run_provenance", {}).get("source_sha256")
            and reproduction.get("pass") is True
            and all((ROOT / artifacts[key]).exists()
                    for key in ("predictions", "ridge_models", "xgboost_model"))
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return "invalid_existing"
    return "done" if valid else "invalid_existing"


def command(fold: int, cell: str, split: dict) -> list[str]:
    return [
        "python3", "scripts/deepis_direct/baselines_at_window.py",
        "--val-chroms", *map(str, split["val"]),
        "--test-chroms", *map(str, split["test"]),
        "--sub-dir", f"clean_outer_baselines/fold{fold}",
        "--out-name", f"{cell}_aggregate.json",
        "--input-scaling", "train_robust",
        "--input-source", "h5_float32",
        "--cells", cell,
    ]


def main() -> int:
    rows = []
    job_id = 0
    for fold, split in FOLDS.items():
        for cell in CELLS:
            job_id += 1
            out_dir = ROOT / f"results/deepis_direct/clean_outer_baselines/fold{fold}"
            rows.append({
                "job_id": f"{job_id:03d}",
                "fold": fold,
                "cell": cell,
                "val_chroms": ",".join(map(str, split["val"])),
                "test_chroms": ",".join(map(str, split["test"])),
                "out_dir": str(out_dir.relative_to(ROOT)),
                "status": expected_status(out_dir, cell, split),
                "command": shlex.join(command(fold, cell, split)),
            })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    counts = {
        status: sum(row["status"] == status for row in rows)
        for status in sorted({row["status"] for row in rows})
    }
    print(f"wrote {OUT} rows={len(rows)} status={counts}")
    print("design=same-input/window/fold deterministic shallow controls")
    return 1 if counts.get("invalid_existing", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
