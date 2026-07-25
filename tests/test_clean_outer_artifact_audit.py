from __future__ import annotations

import os

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from scripts.deepis_direct.verify_clean_outer_artifacts import (
    FREEZE_PATH,
    audit_run,
    load_json,
)


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))
SOURCE_RUN = ROOT / "results/deepis_direct/CLEAN_OOF_F0_h1hesc_seed42"
REQUIRED = ("summary.json", "history.json", "best.pt", "test_predictions.npz")


pytestmark = pytest.mark.skipif(
    not all((SOURCE_RUN / name).exists() for name in REQUIRED),
    reason="formal clean OOF integration artifact is not present",
)


@pytest.fixture
def copied_run(tmp_path: Path) -> Path:
    run = tmp_path / SOURCE_RUN.name
    run.mkdir()
    for name in REQUIRED:
        shutil.copy2(SOURCE_RUN / name, run / name)
    return run


def run_audit(run: Path) -> dict:
    return audit_run(run, "h1hesc", 0, 42, load_json(FREEZE_PATH))


def test_completed_formal_run_passes_strict_artifact_audit(copied_run: Path) -> None:
    report = run_audit(copied_run)
    assert report["pass"], report["errors"]


def test_seed_mutation_is_rejected(copied_run: Path) -> None:
    path = copied_run / "summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["train_config"]["seed"] = 13
    path.write_text(json.dumps(payload), encoding="utf-8")
    report = run_audit(copied_run)
    assert not report["pass"]
    assert any("seed mismatch" in error for error in report["errors"])


def test_source_hash_mutation_is_rejected(copied_run: Path) -> None:
    path = copied_run / "summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["run_provenance"]["source_sha256"]["src/deepis_direct/train.py"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")
    report = run_audit(copied_run)
    assert not report["pass"]
    assert any("source hashes" in error for error in report["errors"])


def test_prediction_chromosome_mutation_is_rejected(copied_run: Path) -> None:
    path = copied_run / "test_predictions.npz"
    with np.load(path) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    arrays["chrom"][0] = 13
    np.savez_compressed(path, **arrays)
    report = run_audit(copied_run)
    assert not report["pass"]
    assert any("chromosome set mismatch" in error for error in report["errors"])
