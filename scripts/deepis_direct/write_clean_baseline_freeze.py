#!/usr/bin/env python3
"""Freeze clean-baseline code/input identity before formal baseline outcomes."""
from __future__ import annotations

import os

from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import sklearn
import xgboost


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
MAIN_FREEZE = ROOT / "results/deepis_direct/clean_outer_cv/freeze_manifest.json"
OUT = ROOT / "results/deepis_direct/clean_outer_baselines/freeze_manifest.json"
DESIGN = ROOT / "reports/manuscript_restructure_20260710/clean_baseline_design.md"
SOURCE_FILES = (
    "scripts/deepis_direct/baselines_at_window.py",
    "scripts/deepis_direct/verify_clean_baseline_artifacts.py",
    "scripts/deepis_direct/make_clean_baseline_manifest.py",
    "scripts/deepis_direct/run_clean_baseline_queue.py",
    "scripts/deepis_direct/write_clean_baseline_freeze.py",
    "scripts/deepis_direct/make_clean_outer_manifest.py",
    "src/deepis_direct/baselines.py",
    "src/deepis_direct/data.py",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity(relative: str) -> dict:
    path = ROOT / relative
    stat = path.stat()
    return {
        "path": relative,
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": file_sha256(path),
    }


def main() -> int:
    existing_formal = list((OUT.parent).glob("fold*/*_test_preds.npz"))
    if existing_formal:
        raise SystemExit(
            "formal baseline predictions already exist; version the freeze explicitly: "
            + ", ".join(str(path) for path in existing_formal[:3])
        )
    main_freeze = json.loads(MAIN_FREEZE.read_text(encoding="utf-8"))
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "immutable code/input identity for deterministic same-fold clean shallow baselines",
        "scientific_status": "retrospective internal OOF controls, not external validation",
        "main_oof_freeze_manifest_sha256": main_freeze["manifest_sha256"],
        "design_sha256": file_sha256(DESIGN),
        "expected_jobs": 20,
        "source_files": {relative: identity(relative) for relative in SOURCE_FILES},
        "input_files": main_freeze["input_files"],
        "fold_design_sha256": main_freeze["fold_design_sha256"],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "guardrails": [
            "Use train_robust on h5_float32 and the exact main OOF folds.",
            "Ridge alpha and XGBoost rounds are selected on validation only.",
            "XGBoost predictions use iteration_range=(0,best_iteration+1).",
            "The comparison is task-specific and does not establish universal architecture superiority.",
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "out": str(OUT),
        "manifest_sha256": payload["manifest_sha256"],
        "source_files": len(SOURCE_FILES),
        "expected_jobs": payload["expected_jobs"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
