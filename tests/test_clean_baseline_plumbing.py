from __future__ import annotations

import os

import hashlib
import math
from pathlib import Path

import numpy as np

from scripts.deepis_direct.baselines_at_window import (
    SOURCE_FILES,
    _feature_names,
    _json_safe,
    _metrics,
    _run_provenance,
    _xgb_best_iteration_range,
)


ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[1]))


def test_feature_names_match_six_groups_by_six_tracks() -> None:
    names = _feature_names()
    assert len(names) == 36
    assert [names[index] for index in (1, 7, 13, 19, 25, 31)] == [
        "mean:CTCF",
        "max:CTCF",
        "std:CTCF",
        "center:CTCF",
        "center_50kb_mean:CTCF",
        "center_200kb_mean:CTCF",
    ]


def test_nonfinite_metrics_are_serialized_as_json_null() -> None:
    metrics = _metrics(np.ones(5), np.arange(5, dtype=np.float64))
    assert math.isnan(metrics["pearson"])
    assert math.isnan(metrics["spearman"])
    safe = _json_safe(metrics)
    assert safe["pearson"] is None
    assert safe["spearman"] is None
    assert safe["rmse"] is not None
    assert safe["mae"] is not None


def test_xgboost_prediction_range_includes_validation_best_tree() -> None:
    class Booster:
        best_iteration = 17

    assert _xgb_best_iteration_range(Booster()) == (0, 18)


def test_baseline_provenance_hashes_all_used_sources() -> None:
    provenance = _run_provenance()
    assert set(provenance["source_sha256"]) == set(SOURCE_FILES)
    for relative in SOURCE_FILES:
        expected = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert provenance["source_sha256"][relative] == expected
    assert provenance["xgboost"] == "3.2.0"
