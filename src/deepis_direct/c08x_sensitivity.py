"""Outcome-blind technical utilities for the frozen C08-X Tier-B preflight.

This module deliberately contains no filesystem, HDF5, checkpoint, or GPU
entry point.  It implements only deterministic, fail-closed pure functions
needed to decide whether matched natural-window sensitivity is technically
admissible.  In particular, donor matching cannot accept outcomes, boundary
annotations, predictions, or estimated effects.

The scientific contract is frozen in
``reports/manuscript_restructure_20260710/clean_c08x_biology_design.md``.
Passing these utilities can authorize a later technical run; it cannot support
causal or mechanistic claims.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors


N_CHANNELS = 6
MATCH_WINDOW_BINS = 1_500
OOD_FEATURE_DIM = 66
DEFAULT_OFFSETS = tuple(range(-5, 6))

MATCHING_SUMMARY_NAMES = (
    "center_mean",
    "center_p95",
    "left_mean",
    "right_mean",
    "union_mean",
    "union_sd",
)

DONOR_MATCHING_ALLOWED_FIELDS = frozenset(
    {
        "donor_id",
        "cell",
        "fold",
        "chrom",
        "pos",
        "matching_summaries",
        "standardized_summaries",
        "group_score",
        "eligible_low",
        "eligible_sham",
        "reuse_count",
    }
)

_FORBIDDEN_MATCHING_EXACT = frozenset(
    {
        "y",
        "target",
        "outcome",
        "label",
        "boundary",
        "boundary_label",
        "boundary_strength",
        "pred",
        "prediction",
        "effect",
        "effect_size",
    }
)
_FORBIDDEN_MATCHING_TOKENS = ("boundary", "prediction", "effect", "outcome", "target")


@dataclass(frozen=True)
class GateResult:
    """One fail-closed preflight gate and its auditable diagnostics."""

    name: str
    passed: bool
    reasons: tuple[str, ...]
    metrics: Mapping[str, Any]


@dataclass(frozen=True)
class ReplayBatchPlan:
    """Exact, unpadded inference slices required by checkpoint replay."""

    n_rows: int
    batch_size: int
    batches: tuple[slice, ...]
    padding: bool = False
    autocast: bool = False

    @property
    def last_batch_size(self) -> int:
        last = self.batches[-1]
        return int(last.stop - last.start)


@dataclass(frozen=True)
class RobustStandardizer:
    """Training-only coordinatewise median/IQR standardization state."""

    median: np.ndarray
    iqr: np.ndarray


@dataclass(frozen=True)
class DonorSelection:
    """Deterministic donor selection without mutation of reuse counts."""

    gate: GateResult
    indices: np.ndarray
    donor_ids: tuple[str, ...]
    rms_distances: np.ndarray
    max_abs_distances: np.ndarray
    next_reuse_counts: np.ndarray


@dataclass(frozen=True)
class KNNCalibration:
    """LOCO natural-low 5NN calibration scores and the fixed Q95 cutoff."""

    scores: np.ndarray
    threshold: float
    k: int
    quantile: float


@dataclass(frozen=True)
class KNNRetentionResult:
    """Pairwise 5NN retention gate; retained pairs have no failing donor."""

    gate: GateResult
    pair_pass_mask: np.ndarray


@dataclass(frozen=True)
class LogisticCVResult:
    """Fixed grouped-CV classifier utility output."""

    auc: float
    fold_auc: np.ndarray
    oof_probability: np.ndarray
    fold_index: np.ndarray


@dataclass(frozen=True)
class TierBPreflight:
    """Aggregate technical authorization.  The initial/default state is NO-GO."""

    state: str
    passed: bool
    failed_gates: tuple[str, ...]
    gates: Mapping[str, GateResult]


def _failure(name: str, *reasons: str, metrics: Mapping[str, Any] | None = None) -> GateResult:
    return GateResult(name=name, passed=False, reasons=tuple(reasons), metrics=dict(metrics or {}))


def _success(name: str, metrics: Mapping[str, Any] | None = None) -> GateResult:
    return GateResult(name=name, passed=True, reasons=(), metrics=dict(metrics or {}))


def _finite_float_array(value: Any, name: str, ndim: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def eleven_point_indices(anchor_index: int, n_rows: int) -> np.ndarray:
    """Return exact consecutive row indices for ``k=-5..5``.

    The helper raises on either edge rather than clipping or padding.
    """

    if isinstance(anchor_index, (bool, np.bool_)) or not isinstance(anchor_index, (int, np.integer)):
        raise TypeError("anchor_index must be an integer")
    if isinstance(n_rows, (bool, np.bool_)) or not isinstance(n_rows, (int, np.integer)):
        raise TypeError("n_rows must be an integer")
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    indices = int(anchor_index) + np.asarray(DEFAULT_OFFSETS, dtype=np.int64)
    if indices[0] < 0 or indices[-1] >= int(n_rows):
        raise IndexError("11-point neighbour rows would cross an array boundary")
    return indices


def eleven_point_slices(
    full_window_bins: int = 2_000,
    crop_start: int = 300,
    crop_stop: int = 1_700,
    stride_bins: int = 10,
) -> tuple[slice, ...]:
    """Return ``W_k = X[:, 300+10k:1700+10k]`` for ``k=-5..5``."""

    values = (full_window_bins, crop_start, crop_stop, stride_bins)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in values):
        raise TypeError("slice parameters must be integers")
    if (full_window_bins, crop_start, crop_stop, stride_bins) != (2_000, 300, 1_700, 10):
        raise ValueError("C08-X fixes W_k geometry at 2000 bins, 300:1700, stride 10")
    slices = tuple(
        slice(crop_start + stride_bins * k, crop_stop + stride_bins * k)
        for k in DEFAULT_OFFSETS
    )
    if slices[0].start < 0 or slices[-1].stop > full_window_bins:
        raise IndexError("shifted W_k crop crosses the full-window boundary")
    widths = {int(item.stop - item.start) for item in slices}
    if widths != {crop_stop - crop_start}:
        raise AssertionError("internal error: W_k widths are inconsistent")
    return slices


def _bitwise_equal(left: np.ndarray, right: np.ndarray) -> bool:
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    left_bytes = np.ascontiguousarray(left).view(np.uint8)
    right_bytes = np.ascontiguousarray(right).view(np.uint8)
    return bool(np.array_equal(left_bytes, right_bytes))


def neighbor_row_identity_gate(
    x: np.ndarray,
    chrom: np.ndarray,
    pos: np.ndarray,
    valid: np.ndarray,
    anchor_index: int,
    *,
    expected_step_bp: int = 10_000,
    expected_channels: int | None = N_CHANNELS,
) -> GateResult:
    """Verify coherent 11-row geometry and bitwise ``W_k`` identity.

    ``x`` must already contain exactly the raw channels intended for
    substitution.  Each shifted crop from the anchor row is compared byte for
    byte with the unshifted ``300:1700`` crop of its matching neighbour row.
    """

    name = "neighbor_row_identity"
    try:
        chrom_array = np.asarray(chrom)
        pos_array = np.asarray(pos)
        valid_array = np.asarray(valid)
        x_shape = getattr(x, "shape", None)
        if x_shape is None or len(x_shape) != 3:
            raise ValueError("x must have shape (rows, channels, bins)")
        n_rows, n_channels, n_bins = (int(value) for value in x_shape)
        if expected_channels is not None and n_channels != expected_channels:
            raise ValueError(f"x must contain exactly {expected_channels} selected channels")
        if chrom_array.shape != (n_rows,) or pos_array.shape != (n_rows,) or valid_array.shape != (n_rows,):
            raise ValueError("chrom, pos, and valid must align one-to-one with x rows")
        if expected_step_bp != 10_000 or expected_channels != N_CHANNELS:
            raise ValueError("C08-X fixes a 10-kb step and exactly six substituted channels")
        indices = eleven_point_indices(anchor_index, n_rows)
        slices = eleven_point_slices(full_window_bins=n_bins)
        if not np.asarray(valid_array[indices], dtype=bool).all():
            raise ValueError("all 11 neighbour rows must be valid")
        if len(np.unique(chrom_array[indices])) != 1:
            raise ValueError("11-point window crosses a chromosome boundary")
        neighbor_pos = np.asarray(pos_array[indices], dtype=np.int64)
        if not np.all(np.diff(neighbor_pos) == expected_step_bp):
            raise ValueError("11-point rows are not contiguous at the expected genomic step")
        # Index only the 11 relevant rows.  This keeps the gate usable with an
        # HDF5-like array without materializing the full formal matrix.
        anchor_row = np.asarray(x[int(anchor_index)])
        neighbor_rows = np.asarray(x[indices])
        if anchor_row.shape != (n_channels, n_bins) or neighbor_rows.shape != (
            len(indices),
            n_channels,
            n_bins,
        ):
            raise ValueError("x row indexing returned an unexpected shape")
        if not np.issubdtype(anchor_row.dtype, np.number) or not np.issubdtype(
            neighbor_rows.dtype, np.number
        ):
            raise ValueError("x must contain numeric raw data")
        if not np.isfinite(anchor_row).all() or not np.isfinite(neighbor_rows).all():
            raise ValueError("the 11-point x rows must be finite")
        center_crop = slices[len(DEFAULT_OFFSETS) // 2]
        mismatches: list[int] = []
        for offset_index, shifted_crop in enumerate(slices):
            anchor_crop = anchor_row[:, shifted_crop]
            neighbor_crop = neighbor_rows[offset_index, :, center_crop]
            if not _bitwise_equal(anchor_crop, neighbor_crop):
                mismatches.append(DEFAULT_OFFSETS[offset_index])
        if mismatches:
            return _failure(
                name,
                "one or more W_k crops are not bitwise identical to neighbour-row crops",
                metrics={"mismatch_offsets": tuple(mismatches), "n_mismatches": len(mismatches)},
            )
        return _success(
            name,
            metrics={
                "anchor_index": int(anchor_index),
                "first_index": int(indices[0]),
                "last_index": int(indices[-1]),
                "crop_bins": int(center_crop.stop - center_crop.start),
            },
        )
    except (IndexError, TypeError, ValueError) as exc:
        return _failure(name, str(exc))


def event_priority_sha256(cell: str, chrom: int | str, pos: int) -> str:
    """Return frozen ``SHA256('C08B_v1|cell|chrom|pos')`` priority."""

    if not isinstance(cell, str) or not cell:
        raise ValueError("cell must be a nonempty string")
    if isinstance(pos, (bool, np.bool_)) or not isinstance(pos, (int, np.integer)):
        raise TypeError("pos must be an integer")
    if int(pos) < 0:
        raise ValueError("pos must be nonnegative")
    payload = f"C08B_v1|{cell}|{chrom}|{int(pos)}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def deterministic_event_thinning(
    cell: Sequence[str] | np.ndarray,
    chrom: Sequence[int | str] | np.ndarray,
    pos: Sequence[int] | np.ndarray,
    *,
    min_distance_bp: int = 1_600_000,
    max_events_per_cell: int = 1_000,
) -> np.ndarray:
    """Greedily thin events in SHA priority order, independently per cell."""

    cells = np.asarray(cell)
    chromosomes = np.asarray(chrom)
    positions = np.asarray(pos)
    if cells.ndim != 1 or chromosomes.ndim != 1 or positions.ndim != 1:
        raise ValueError("cell, chrom, and pos must be one-dimensional")
    if not (len(cells) == len(chromosomes) == len(positions)):
        raise ValueError("cell, chrom, and pos must have equal length")
    if min_distance_bp != 1_600_000 or max_events_per_cell != 1_000:
        raise ValueError("C08-X fixes event spacing at 1.6 Mb and the per-cell cap at 1000")
    try:
        positions_int = positions.astype(np.int64, casting="safe", copy=False)
    except TypeError as exc:
        raise ValueError("pos must contain exact integers") from exc
    if np.any(positions_int < 0):
        raise ValueError("pos must be nonnegative")
    keys = [(str(cells[i]), str(chromosomes[i]), int(positions_int[i])) for i in range(len(cells))]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (cell, chrom, pos) events are not allowed")
    priorities = [event_priority_sha256(*key) for key in keys]
    order = sorted(
        range(len(keys)),
        key=lambda i: (priorities[i], keys[i][0], keys[i][1], keys[i][2]),
    )
    retained: list[int] = []
    retained_by_locus: dict[tuple[str, str], list[int]] = {}
    count_by_cell: dict[str, int] = {}
    for index in order:
        event_cell, event_chrom, event_pos = keys[index]
        if count_by_cell.get(event_cell, 0) >= max_events_per_cell:
            continue
        locus = (event_cell, event_chrom)
        prior_positions = retained_by_locus.setdefault(locus, [])
        if any(abs(event_pos - previous) < min_distance_bp for previous in prior_positions):
            continue
        retained.append(index)
        prior_positions.append(event_pos)
        count_by_cell[event_cell] = count_by_cell.get(event_cell, 0) + 1
    return np.asarray(retained, dtype=np.int64)


def _window_batch(windows: Any, name: str = "windows") -> tuple[np.ndarray, bool]:
    array = _finite_float_array(windows, name)
    was_single = array.ndim == 2
    if was_single:
        array = array[None, ...]
    if array.ndim != 3 or array.shape[1:] != (N_CHANNELS, MATCH_WINDOW_BINS):
        raise ValueError(
            f"{name} must have shape ({N_CHANNELS}, {MATCH_WINDOW_BINS}) or "
            f"(n, {N_CHANNELS}, {MATCH_WINDOW_BINS})"
        )
    return array, was_single


def matching_summaries(windows: Any) -> np.ndarray:
    """Compute the frozen six summaries per channel (36 coordinates total).

    The center region contains the center bin plus 25 bins on either side
    (51 bins).  Left and right slices use the frozen half-open intervals
    ``[-250,-50)`` and ``[50,250)``.  The union is the full 1,500-bin window;
    its SD uses ``ddof=0``.
    """

    array, was_single = _window_batch(windows)
    center = MATCH_WINDOW_BINS // 2
    center_region = array[:, :, center - 25 : center + 26]
    left_region = array[:, :, center - 250 : center - 50]
    right_region = array[:, :, center + 50 : center + 250]
    features = np.stack(
        (
            center_region.mean(axis=-1),
            np.quantile(center_region, 0.95, axis=-1, method="linear"),
            left_region.mean(axis=-1),
            right_region.mean(axis=-1),
            array.mean(axis=-1),
            array.std(axis=-1, ddof=0),
        ),
        axis=-1,
    ).reshape(len(array), N_CHANNELS * len(MATCHING_SUMMARY_NAMES))
    if not np.isfinite(features).all():
        raise ValueError("matching summaries contain a nonfinite coordinate")
    return features[0] if was_single else features


def fit_robust_standardizer(training_features: Any, *, expected_dim: int | None = None) -> RobustStandardizer:
    """Fit coordinatewise training median/IQR, failing on zero IQR or NaN."""

    training = _finite_float_array(training_features, "training_features", ndim=2)
    if len(training) < 2 or training.shape[1] == 0:
        raise ValueError("training_features must contain at least two rows and one coordinate")
    if expected_dim is not None and training.shape[1] != expected_dim:
        raise ValueError(f"training_features must have exactly {expected_dim} coordinates")
    q25, median, q75 = np.quantile(training, (0.25, 0.5, 0.75), axis=0, method="linear")
    iqr = q75 - q25
    if not np.isfinite(median).all() or not np.isfinite(iqr).all():
        raise ValueError("training median/IQR contains a nonfinite coordinate")
    zero = np.flatnonzero(iqr <= 0)
    if len(zero):
        raise ValueError(f"training IQR must be positive in every coordinate; zero at {zero.tolist()}")
    return RobustStandardizer(median=np.asarray(median), iqr=np.asarray(iqr))


def fit_matching_standardizer(training_summaries: Any) -> RobustStandardizer:
    """Fit the fixed 36-D training-only matching standardizer."""

    return fit_robust_standardizer(
        training_summaries,
        expected_dim=N_CHANNELS * len(MATCHING_SUMMARY_NAMES),
    )


def fit_ood_standardizer(training_diagnostics: Any) -> RobustStandardizer:
    """Fit the fixed 66-D training-only OOD median/IQR standardizer."""

    return fit_robust_standardizer(training_diagnostics, expected_dim=OOD_FEATURE_DIM)


def apply_robust_standardizer(features: Any, state: RobustStandardizer) -> np.ndarray:
    """Apply an already fitted median/IQR state without refitting."""

    array = _finite_float_array(features, "features")
    median = _finite_float_array(state.median, "state.median", ndim=1)
    iqr = _finite_float_array(state.iqr, "state.iqr", ndim=1)
    if median.shape != iqr.shape or np.any(iqr <= 0):
        raise ValueError("standardizer state has incompatible or nonpositive IQR coordinates")
    if array.shape[-1] != len(median):
        raise ValueError("features do not match the fitted standardizer dimension")
    transformed = (array - median) / iqr
    if not np.isfinite(transformed).all():
        raise ValueError("standardized features contain a nonfinite coordinate")
    return transformed


def caliper_distances(recipient: Any, donors: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return RMS and maximum absolute standardized differences per donor."""

    recipient_array = _finite_float_array(recipient, "recipient", ndim=1)
    donor_array = _finite_float_array(donors, "donors", ndim=2)
    if donor_array.shape[1] != len(recipient_array):
        raise ValueError("recipient and donor summary dimensions differ")
    difference = donor_array - recipient_array[None, :]
    rms = np.sqrt(np.mean(difference * difference, axis=1))
    maximum = np.max(np.abs(difference), axis=1)
    return rms, maximum


def validate_donor_matching_fields(fields: Mapping[str, Any] | Sequence[str]) -> tuple[str, ...]:
    """Reject all outcome-derived and non-whitelisted donor-matching fields."""

    names = tuple(fields.keys()) if isinstance(fields, Mapping) else tuple(fields)
    normalized = {str(name).strip().lower() for name in names}
    forbidden = sorted(
        name
        for name in normalized
        if name in _FORBIDDEN_MATCHING_EXACT
        or any(token in name for token in _FORBIDDEN_MATCHING_TOKENS)
    )
    if forbidden:
        raise ValueError(f"outcome-derived donor-matching fields are forbidden: {forbidden}")
    unknown = sorted(normalized - DONOR_MATCHING_ALLOWED_FIELDS)
    if unknown:
        raise ValueError(f"non-whitelisted donor-matching fields are forbidden: {unknown}")
    return tuple(sorted(normalized))


def select_donor_matches(
    recipient_standardized_summaries: Any,
    donor_table: Mapping[str, Any],
    *,
    eligibility_field: str,
    n_donors: int = 5,
    max_reuse: int = 5,
    rms_caliper: float = 0.50,
    max_abs_caliper: float = 1.0,
    recipient_group_score: float | None = None,
    max_group_score_difference: float | None = None,
) -> DonorSelection:
    """Select deterministic calipered donors while enforcing the API whitelist.

    Donors are ordered by RMS distance, maximum difference, stable donor ID,
    then input index.  The input reuse counts are never mutated.
    """

    gate_name = "donor_selection"
    validate_donor_matching_fields(donor_table)
    if eligibility_field not in {"eligible_low", "eligible_sham"}:
        raise ValueError("eligibility_field must be eligible_low or eligible_sham")
    required = {"donor_id", "standardized_summaries", "reuse_count", eligibility_field}
    missing = sorted(required - set(donor_table))
    if missing:
        raise ValueError(f"donor_table is missing required fields: {missing}")
    if (n_donors, max_reuse, rms_caliper, max_abs_caliper) != (5, 5, 0.50, 1.0):
        raise ValueError("C08-X fixes five donors, reuse<=5, RMS<=0.50, and max|SMD|<=1.0")
    summaries = _finite_float_array(
        donor_table["standardized_summaries"], "standardized_summaries", ndim=2
    )
    if summaries.shape[1] != N_CHANNELS * len(MATCHING_SUMMARY_NAMES):
        raise ValueError("standardized_summaries must contain the fixed 36 matching coordinates")
    n_candidates = len(summaries)
    donor_ids = np.asarray(donor_table["donor_id"]).astype(str)
    reuse = np.asarray(donor_table["reuse_count"])
    eligible = np.asarray(donor_table[eligibility_field])
    if donor_ids.shape != (n_candidates,) or reuse.shape != (n_candidates,) or eligible.shape != (n_candidates,):
        raise ValueError("all donor_table fields must align with standardized_summaries rows")
    if len(set(donor_ids.tolist())) != n_candidates:
        raise ValueError("donor_id values must be unique")
    if not np.issubdtype(reuse.dtype, np.integer) or np.any(reuse < 0):
        raise ValueError("reuse_count must contain nonnegative integers")
    eligible = eligible.astype(bool)
    if max_group_score_difference is not None:
        if recipient_group_score is None or "group_score" not in donor_table:
            raise ValueError("group-score caliper requires recipient_group_score and donor group_score")
        if not np.isfinite(recipient_group_score) or max_group_score_difference != 0.05:
            raise ValueError("C08-X fixes the sham group-score caliper at 0.05")
        group_score = _finite_float_array(donor_table["group_score"], "group_score", ndim=1)
        if group_score.shape != (n_candidates,):
            raise ValueError("group_score must align with donor rows")
        eligible &= np.abs(group_score - float(recipient_group_score)) <= max_group_score_difference
    rms, maximum = caliper_distances(recipient_standardized_summaries, summaries)
    eligible &= reuse < max_reuse
    eligible &= rms <= rms_caliper
    eligible &= maximum <= max_abs_caliper
    candidate_indices = np.flatnonzero(eligible).tolist()
    candidate_indices.sort(key=lambda i: (float(rms[i]), float(maximum[i]), donor_ids[i], int(i)))
    if len(candidate_indices) < n_donors:
        gate = _failure(
            gate_name,
            f"only {len(candidate_indices)} eligible donors remain; {n_donors} are required",
            metrics={"eligible_donors": len(candidate_indices), "required_donors": n_donors},
        )
        return DonorSelection(
            gate=gate,
            indices=np.empty(0, dtype=np.int64),
            donor_ids=(),
            rms_distances=np.empty(0, dtype=np.float64),
            max_abs_distances=np.empty(0, dtype=np.float64),
            next_reuse_counts=reuse.astype(np.int64, copy=True),
        )
    selected = np.asarray(candidate_indices[:n_donors], dtype=np.int64)
    next_reuse = reuse.astype(np.int64, copy=True)
    next_reuse[selected] += 1
    if np.any(next_reuse[selected] > max_reuse):
        raise AssertionError("internal error: donor reuse exceeded the fixed cap")
    gate = _success(
        gate_name,
        metrics={
            "selected_donors": int(len(selected)),
            "median_rms": float(np.median(rms[selected])),
            "max_rms": float(np.max(rms[selected])),
            "max_abs_difference": float(np.max(maximum[selected])),
        },
    )
    return DonorSelection(
        gate=gate,
        indices=selected,
        donor_ids=tuple(donor_ids[selected].tolist()),
        rms_distances=rms[selected],
        max_abs_distances=maximum[selected],
        next_reuse_counts=next_reuse,
    )


def standardized_mean_differences(left: Any, right: Any) -> np.ndarray:
    """Coordinatewise two-sample SMD using the pooled sample SD."""

    left_array = _finite_float_array(left, "left", ndim=2)
    right_array = _finite_float_array(right, "right", ndim=2)
    if left_array.shape != right_array.shape or len(left_array) < 2:
        raise ValueError("left and right must have the same shape and at least two rows")
    difference = left_array.mean(axis=0) - right_array.mean(axis=0)
    pooled = np.sqrt((left_array.var(axis=0, ddof=1) + right_array.var(axis=0, ddof=1)) / 2.0)
    smd = np.empty_like(difference)
    nonzero = pooled > 0
    smd[nonzero] = difference[nonzero] / pooled[nonzero]
    smd[~nonzero] = np.where(difference[~nonzero] == 0, 0.0, np.sign(difference[~nonzero]) * np.inf)
    return smd


def matching_support_gate(
    *,
    eligible_recipients: int,
    retained_folds: Any,
    retained_chrom: Any,
    recipient_summaries: Any,
    matched_donor_summaries: Any,
    matching_rms: Any,
    donor_counts: Any,
    required_folds: Sequence[int] = (0, 1, 2, 3, 4),
) -> GateResult:
    """Evaluate every frozen per-cell joint-group support requirement."""

    name = "matching_support"
    try:
        if (
            isinstance(eligible_recipients, (bool, np.bool_))
            or not isinstance(eligible_recipients, (int, np.integer))
            or eligible_recipients <= 0
        ):
            raise ValueError("eligible_recipients must be a positive integer")
        if tuple(required_folds) != (0, 1, 2, 3, 4):
            raise ValueError("C08-X fixes the required folds at 0,1,2,3,4")
        folds_raw = np.asarray(retained_folds)
        chrom_raw = np.asarray(retained_chrom)
        try:
            folds = folds_raw.astype(np.int64, casting="safe", copy=False)
            chrom = chrom_raw.astype(np.int64, casting="safe", copy=False)
        except TypeError as exc:
            raise ValueError("retained folds and chromosomes must be exact integers") from exc
        recipients = _finite_float_array(recipient_summaries, "recipient_summaries", ndim=2)
        donors = _finite_float_array(matched_donor_summaries, "matched_donor_summaries", ndim=2)
        rms = _finite_float_array(matching_rms, "matching_rms")
        counts = np.asarray(donor_counts)
        n_pairs = len(recipients)
        if n_pairs > eligible_recipients:
            raise ValueError("retained pairs cannot exceed eligible recipients")
        if donors.shape != recipients.shape:
            raise ValueError("recipient and matched-donor summaries must have identical shape")
        if recipients.shape[1] != N_CHANNELS * len(MATCHING_SUMMARY_NAMES):
            raise ValueError("support summaries must contain the fixed 36 matching coordinates")
        if folds.shape != (n_pairs,) or chrom.shape != (n_pairs,) or counts.shape != (n_pairs,):
            raise ValueError("fold, chromosome, and donor counts must align with retained pairs")
        if rms.shape != (n_pairs, 5):
            raise ValueError("matching_rms must contain exactly five donor distances per pair")
        if not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
            raise ValueError("donor_counts must contain nonnegative integers")
        coverage = n_pairs / float(eligible_recipients)
        unique_chrom, chrom_counts = np.unique(chrom, return_counts=True)
        max_chrom_share = float(chrom_counts.max() / n_pairs) if n_pairs else 1.0
        smd = standardized_mean_differences(recipients, donors) if n_pairs >= 2 else np.array([np.inf])
        mean_abs_smd = float(np.mean(np.abs(smd)))
        max_abs_smd = float(np.max(np.abs(smd)))
        median_rms = float(np.median(rms))
        p95_rms = float(np.quantile(rms, 0.95, method="linear"))
        reasons: list[str] = []
        if coverage < 0.80:
            reasons.append("recipient coverage is below 80%")
        if n_pairs < 150:
            reasons.append("fewer than 150 event-control pairs remain")
        if set(np.asarray(folds).tolist()) != set(required_folds):
            reasons.append("retained pairs do not cover exactly all five required folds")
        if len(unique_chrom) < 8:
            reasons.append("fewer than eight chromosomes remain")
        if max_chrom_share > 0.30:
            reasons.append("one chromosome contributes more than 30% of retained pairs")
        if not np.isfinite(mean_abs_smd) or mean_abs_smd > 0.10:
            reasons.append("mean absolute SMD exceeds 0.10")
        if not np.isfinite(max_abs_smd) or max_abs_smd > 0.20:
            reasons.append("maximum absolute SMD exceeds 0.20")
        if median_rms > 0.35:
            reasons.append("median matching RMS exceeds 0.35")
        if p95_rms > 0.50:
            reasons.append("p95 matching RMS exceeds 0.50")
        if not np.all(counts == 5):
            reasons.append("every retained pair must have exactly five valid donors")
        metrics = {
            "eligible_recipients": int(eligible_recipients),
            "retained_pairs": int(n_pairs),
            "coverage": float(coverage),
            "n_folds": int(len(np.unique(folds))),
            "n_chromosomes": int(len(unique_chrom)),
            "max_chromosome_share": max_chrom_share,
            "mean_abs_smd": mean_abs_smd,
            "max_abs_smd": max_abs_smd,
            "median_matching_rms": median_rms,
            "p95_matching_rms": p95_rms,
            "all_have_five_donors": bool(np.all(counts == 5)),
        }
        return _failure(name, *reasons, metrics=metrics) if reasons else _success(name, metrics)
    except (TypeError, ValueError) as exc:
        return _failure(name, str(exc))


def _rowwise_correlation(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_centered = left - left.mean(axis=-1, keepdims=True)
    right_centered = right - right.mean(axis=-1, keepdims=True)
    numerator = np.sum(left_centered * right_centered, axis=-1)
    denominator = np.sqrt(
        np.sum(left_centered * left_centered, axis=-1)
        * np.sum(right_centered * right_centered, axis=-1)
    )
    if np.any(denominator <= 0) or not np.isfinite(denominator).all():
        raise ValueError("pairwise correlation is undefined for a zero-variance channel region")
    result = numerator / denominator
    if not np.isfinite(result).all():
        raise ValueError("pairwise correlation produced a nonfinite value")
    return result


def ood_diagnostic_features(windows: Any) -> np.ndarray:
    """Return the fixed 66-D OOD diagnostic for six 1,500-bin channels.

    Coordinates 0..35 are the matching summaries.  The remaining 30 are,
    for channel pairs in lexicographic ``i<j`` order, the center +/-100-bin
    correlation followed by the full-union correlation.
    """

    array, was_single = _window_batch(windows)
    summaries = matching_summaries(array)
    center = MATCH_WINDOW_BINS // 2
    center_region = array[:, :, center - 100 : center + 101]
    correlations: list[np.ndarray] = []
    for left_channel in range(N_CHANNELS):
        for right_channel in range(left_channel + 1, N_CHANNELS):
            correlations.append(
                _rowwise_correlation(
                    center_region[:, left_channel, :], center_region[:, right_channel, :]
                )
            )
            correlations.append(
                _rowwise_correlation(array[:, left_channel, :], array[:, right_channel, :])
            )
    features = np.concatenate((summaries, np.stack(correlations, axis=1)), axis=1)
    if features.shape[1] != OOD_FEATURE_DIM or not np.isfinite(features).all():
        raise AssertionError("internal error: OOD diagnostic is not finite 66-D")
    return features[0] if was_single else features


def _validate_ood_matrix(value: Any, name: str) -> np.ndarray:
    matrix = _finite_float_array(value, name, ndim=2)
    if matrix.shape[1] != OOD_FEATURE_DIM:
        raise ValueError(f"{name} must have exactly {OOD_FEATURE_DIM} coordinates")
    return matrix


def knn_distances_to_reference(query: Any, reference: Any, *, k: int = 5) -> np.ndarray:
    """Euclidean distance to the fixed fifth-nearest reference row."""

    query_matrix = _validate_ood_matrix(query, "query")
    reference_matrix = _validate_ood_matrix(reference, "reference")
    if k != 5:
        raise ValueError("C08-X fixes k=5")
    if len(reference_matrix) < k:
        raise ValueError("reference must contain at least five rows")
    model = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="brute")
    model.fit(reference_matrix)
    distances, _ = model.kneighbors(query_matrix, return_distance=True)
    scores = distances[:, -1]
    if not np.isfinite(scores).all():
        raise ValueError("5NN distance produced a nonfinite score")
    return scores


def calibrate_loco_5nn(
    natural_low_training: Any,
    training_chrom: Any,
    *,
    k: int = 5,
    quantile: float = 0.95,
) -> KNNCalibration:
    """Calibrate Q95 from natural-low rows using leave-one-chromosome-out refs."""

    features = _validate_ood_matrix(natural_low_training, "natural_low_training")
    chrom = np.asarray(training_chrom)
    if chrom.shape != (len(features),):
        raise ValueError("training_chrom must align with natural-low rows")
    if k != 5 or quantile != 0.95:
        raise ValueError("C08-X fixes k=5 and the calibration quantile at 0.95")
    unique_chrom = np.unique(chrom)
    if len(unique_chrom) < 2:
        raise ValueError("LOCO calibration requires at least two chromosomes")
    scores = np.empty(len(features), dtype=np.float64)
    for chromosome in unique_chrom:
        query_mask = chrom == chromosome
        reference_mask = ~query_mask
        if int(reference_mask.sum()) < k:
            raise ValueError("a LOCO training reference contains fewer than five rows")
        scores[query_mask] = knn_distances_to_reference(
            features[query_mask], features[reference_mask], k=k
        )
    threshold = float(np.quantile(scores, quantile, method="linear"))
    if not np.isfinite(threshold):
        raise ValueError("LOCO 5NN threshold is nonfinite")
    return KNNCalibration(scores=scores, threshold=threshold, k=k, quantile=quantile)


def knn_retention_gate(
    event_donor_distances: Any,
    control_donor_distances: Any,
    *,
    threshold: float,
) -> KNNRetentionResult:
    """Retain only pairs for which every event and control donor passes Q95."""

    name = "ood_5nn"
    try:
        event = _finite_float_array(event_donor_distances, "event_donor_distances", ndim=2)
        control = _finite_float_array(control_donor_distances, "control_donor_distances", ndim=2)
        if event.shape != control.shape or event.shape[1] != 5 or len(event) == 0:
            raise ValueError("event/control distances must share nonempty shape (pairs, 5)")
        if np.any(event < 0) or np.any(control < 0):
            raise ValueError("5NN distances cannot be negative")
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        pair_pass = np.all(event <= threshold, axis=1) & np.all(control <= threshold, axis=1)
        retained_rate = float(pair_pass.mean())
        metrics = {
            "candidate_pairs": int(len(pair_pass)),
            "retained_pairs": int(pair_pass.sum()),
            "retained_rate": retained_rate,
            "threshold": float(threshold),
        }
        gate = (
            _success(name, metrics)
            if retained_rate >= 0.90
            else _failure(name, "5NN retained rate is below 90%", metrics=metrics)
        )
        return KNNRetentionResult(gate=gate, pair_pass_mask=pair_pass)
    except (TypeError, ValueError) as exc:
        return KNNRetentionResult(
            gate=_failure(name, str(exc)), pair_pass_mask=np.empty(0, dtype=bool)
        )


def fixed_grouped_logistic_auc(
    features: Any,
    labels: Any,
    groups: Any,
    *,
    n_splits: int = 5,
) -> LogisticCVResult:
    """Fixed balanced L2 logistic utility with recipient-block GroupKFold."""

    matrix = _validate_ood_matrix(features, "features")
    y = np.asarray(labels)
    group = np.asarray(groups)
    if y.shape != (len(matrix),) or group.shape != (len(matrix),):
        raise ValueError("labels and groups must align with feature rows")
    if n_splits != 5:
        raise ValueError("C08-X fixes grouped CV at five folds")
    try:
        y_int = y.astype(np.int64, casting="safe", copy=False)
    except TypeError as exc:
        raise ValueError("labels must be exact binary integers") from exc
    if set(np.unique(y_int).tolist()) != {0, 1}:
        raise ValueError("labels must contain both binary classes 0 and 1")
    unique_groups = np.unique(group)
    if len(unique_groups) < n_splits:
        raise ValueError("grouped CV requires at least five recipient blocks")
    for value in unique_groups:
        if set(np.unique(y_int[group == value]).tolist()) != {0, 1}:
            raise ValueError("every recipient 10-Mb block must contain both classifier classes")
    splitter = GroupKFold(n_splits=n_splits)
    oof = np.full(len(matrix), np.nan, dtype=np.float64)
    fold_index = np.full(len(matrix), -1, dtype=np.int64)
    fold_auc: list[float] = []
    for fold, (train_index, test_index) in enumerate(splitter.split(matrix, y_int, group)):
        if set(np.unique(y_int[train_index]).tolist()) != {0, 1}:
            raise ValueError(f"training fold {fold} lacks one classifier class")
        if set(np.unique(y_int[test_index]).tolist()) != {0, 1}:
            raise ValueError(f"test fold {fold} lacks one classifier class")
        classifier = LogisticRegression(
            C=1.0,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=1_000,
            class_weight="balanced",
        )
        classifier.fit(matrix[train_index], y_int[train_index])
        probability = classifier.predict_proba(matrix[test_index])[:, 1]
        oof[test_index] = probability
        fold_index[test_index] = fold
        fold_auc.append(float(roc_auc_score(y_int[test_index], probability)))
    if not np.isfinite(oof).all() or np.any(fold_index < 0):
        raise AssertionError("internal error: grouped CV did not score every row exactly once")
    auc = float(roc_auc_score(y_int, oof))
    return LogisticCVResult(
        auc=auc,
        fold_auc=np.asarray(fold_auc, dtype=np.float64),
        oof_probability=oof,
        fold_index=fold_index,
    )


def grouped_bootstrap_auc(
    labels: Any,
    scores: Any,
    groups: Any,
    *,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Bootstrap fixed classifier scores by paired 10-Mb recipient blocks."""

    y = np.asarray(labels)
    score = _finite_float_array(scores, "scores", ndim=1)
    group = np.asarray(groups)
    if y.shape != score.shape or group.shape != score.shape:
        raise ValueError("labels, scores, and groups must have equal one-dimensional shape")
    if np.any((score < 0) | (score > 1)):
        raise ValueError("classifier scores must lie in [0, 1]")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    y_int = y.astype(np.int64, casting="safe", copy=False)
    if set(np.unique(y_int).tolist()) != {0, 1}:
        raise ValueError("labels must be binary")
    unique_groups = np.unique(group)
    if len(unique_groups) < 2:
        raise ValueError("group bootstrap requires at least two groups")
    index_by_group: list[np.ndarray] = []
    for value in unique_groups:
        indices = np.flatnonzero(group == value)
        if set(np.unique(y_int[indices]).tolist()) != {0, 1}:
            raise ValueError("every paired bootstrap group must contain both classes")
        index_by_group.append(indices)
    rng = np.random.default_rng(seed)
    output = np.empty(n_boot, dtype=np.float64)
    for draw in range(n_boot):
        sampled = rng.integers(0, len(index_by_group), size=len(index_by_group))
        indices = np.concatenate([index_by_group[int(item)] for item in sampled])
        output[draw] = float(roc_auc_score(y_int[indices], score[indices]))
    return output


def classifier_ood_gate(
    *,
    actual_auc: float,
    actual_auc_upper_95: float,
    placebo_auc: float,
) -> GateResult:
    """Evaluate the four fixed classifier/OOD thresholds."""

    name = "ood_classifier"
    values = np.asarray((actual_auc, actual_auc_upper_95, placebo_auc), dtype=np.float64)
    if not np.isfinite(values).all():
        return _failure(name, "classifier AUC inputs must be finite")
    if np.any((values < 0) | (values > 1)):
        return _failure(name, "classifier AUC inputs must lie in [0, 1]")
    actual_minus_placebo = float(actual_auc - placebo_auc)
    reasons: list[str] = []
    if actual_auc > 0.60:
        reasons.append("classifier AUC exceeds 0.60")
    if actual_auc_upper_95 > 0.65:
        reasons.append("classifier bootstrap upper 95% bound exceeds 0.65")
    if actual_minus_placebo > 0.05:
        reasons.append("actual-minus-placebo AUC exceeds 0.05")
    if placebo_auc > 0.60:
        reasons.append("placebo AUC exceeds 0.60")
    metrics = {
        "actual_auc": float(actual_auc),
        "actual_auc_upper_95": float(actual_auc_upper_95),
        "placebo_auc": float(placebo_auc),
        "actual_minus_placebo_auc": actual_minus_placebo,
    }
    return _failure(name, *reasons, metrics=metrics) if reasons else _success(name, metrics)


def combine_ood_gates(knn: GateResult, classifier: GateResult) -> GateResult:
    """Combine the independent 5NN and fixed-classifier OOD gates."""

    name = "ood"
    if not isinstance(knn, GateResult) or not isinstance(classifier, GateResult):
        return _failure(name, "both OOD components must be GateResult instances")
    reasons = tuple(
        f"{gate.name}: {reason}"
        for gate in (knn, classifier)
        for reason in (gate.reasons or (("gate failed",) if not gate.passed else ()))
    )
    metrics = {"knn_passed": knn.passed, "classifier_passed": classifier.passed}
    return _success(name, metrics) if knn.passed and classifier.passed else _failure(name, *reasons, metrics=metrics)


def exact_replay_batch_plan(n_rows: int, *, batch_size: int = 256) -> ReplayBatchPlan:
    """Build exact, contiguous batches with a genuinely short final batch."""

    if isinstance(n_rows, (bool, np.bool_)) or not isinstance(n_rows, (int, np.integer)):
        raise TypeError("n_rows must be an integer")
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
        raise TypeError("batch_size must be an integer")
    if n_rows <= 0 or batch_size != 256:
        raise ValueError("n_rows must be positive and C08-X fixes batch_size at 256")
    batches = tuple(slice(start, min(start + batch_size, n_rows)) for start in range(0, n_rows, batch_size))
    if batches[0].start != 0 or batches[-1].stop != n_rows:
        raise AssertionError("internal error: replay batches do not cover all rows")
    for previous, current in zip(batches, batches[1:], strict=False):
        if previous.stop != current.start:
            raise AssertionError("internal error: replay batches overlap or contain a gap")
    if sum(item.stop - item.start for item in batches) != n_rows:
        raise AssertionError("internal error: replay batches imply padding")
    return ReplayBatchPlan(n_rows=int(n_rows), batch_size=batch_size, batches=batches)


def replay_gate(max_abs_errors: Mapping[str, float] | Sequence[float], *, expected_checkpoints: int = 60) -> GateResult:
    """Require all 60 checkpoint replays to be finite and at most 1e-5."""

    name = "checkpoint_replay"
    if expected_checkpoints != 60:
        return _failure(name, "C08-X fixes the formal checkpoint count at 60")
    values = list(max_abs_errors.values()) if isinstance(max_abs_errors, Mapping) else list(max_abs_errors)
    try:
        errors = _finite_float_array(values, "max_abs_errors", ndim=1)
    except ValueError as exc:
        return _failure(name, str(exc))
    reasons: list[str] = []
    if np.any(errors < 0):
        reasons.append("maximum absolute errors cannot be negative")
    if len(errors) != expected_checkpoints:
        reasons.append(f"expected {expected_checkpoints} checkpoint errors, observed {len(errors)}")
    maximum = float(np.max(errors)) if len(errors) else float("inf")
    if maximum > 1e-5:
        reasons.append("checkpoint replay maximum absolute error exceeds 1e-5")
    metrics = {"n_checkpoints": int(len(errors)), "max_abs_error": maximum, "tolerance": 1e-5}
    return _failure(name, *reasons, metrics=metrics) if reasons else _success(name, metrics)


def selfswap_gate(max_abs_errors: Mapping[str, float] | Sequence[float], *, expected_checkpoints: int = 60) -> GateResult:
    """Require every checkpoint self-swap change to be at most 1e-6."""

    name = "self_swap"
    if expected_checkpoints != 60:
        return _failure(name, "C08-X fixes the formal checkpoint count at 60")
    values = list(max_abs_errors.values()) if isinstance(max_abs_errors, Mapping) else list(max_abs_errors)
    try:
        errors = _finite_float_array(values, "selfswap_max_abs_errors", ndim=1)
    except ValueError as exc:
        return _failure(name, str(exc))
    reasons: list[str] = []
    if np.any(errors < 0):
        reasons.append("self-swap maximum absolute errors cannot be negative")
    if len(errors) != expected_checkpoints:
        reasons.append(f"expected {expected_checkpoints} self-swap errors, observed {len(errors)}")
    maximum = float(np.max(errors)) if len(errors) else float("inf")
    if maximum > 1e-6:
        reasons.append("self-swap maximum prediction change exceeds 1e-6")
    metrics = {"n_checkpoints": int(len(errors)), "max_abs_error": maximum, "tolerance": 1e-6}
    return _failure(name, *reasons, metrics=metrics) if reasons else _success(name, metrics)


def sham_artifact_gate(
    *,
    estimate: float,
    ci_low: float,
    ci_high: float,
    sigma_train: float,
) -> GateResult:
    """Require small sham artifact and a confidence interval containing zero."""

    name = "sham_artifact"
    values = np.asarray((estimate, ci_low, ci_high, sigma_train), dtype=np.float64)
    if not np.isfinite(values).all() or sigma_train <= 0 or ci_low > ci_high:
        return _failure(name, "sham inputs must be finite with sigma_train>0 and ordered CI")
    threshold = 0.05 * float(sigma_train)
    reasons: list[str] = []
    if abs(estimate) > threshold:
        reasons.append("absolute sham artifact exceeds 0.05*sigma_train")
    if not (ci_low <= 0 <= ci_high):
        reasons.append("sham confidence interval does not contain zero")
    metrics = {
        "estimate": float(estimate),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "sigma_train": float(sigma_train),
        "absolute_threshold": threshold,
    }
    return _failure(name, *reasons, metrics=metrics) if reasons else _success(name, metrics)


def aggregate_tier_b_preflight(
    *,
    replay: GateResult,
    selfswap: GateResult,
    sham: GateResult,
    support: GateResult,
    ood: GateResult,
    identity: GateResult | None = None,
) -> TierBPreflight:
    """Authorize Tier B only when every required outcome-blind gate passes.

    ``identity`` is optional only at the Python call boundary so missing state
    can be represented explicitly; omission always yields NO-GO.
    """

    supplied = {
        "identity": identity,
        "replay": replay,
        "selfswap": selfswap,
        "sham": sham,
        "support": support,
        "ood": ood,
    }
    gates: dict[str, GateResult] = {}
    failed: list[str] = []
    for label, gate in supplied.items():
        if gate is None:
            gate = _failure(label, f"required {label} gate was not supplied")
        elif not isinstance(gate, GateResult):
            gate = _failure(label, f"{label} must be a GateResult")
        elif gate.passed and gate.reasons:
            gate = _failure(label, f"{label} is internally inconsistent: passed with failure reasons")
        gates[label] = gate
        if not gate.passed:
            failed.append(label)
    passed = not failed
    return TierBPreflight(
        state="GO" if passed else "NO-GO",
        passed=passed,
        failed_gates=tuple(failed),
        gates=gates,
    )


def q_estimand(
    d_sham_event: Any,
    d_low_event: Any,
    d_sham_control: Any,
    d_low_control: Any,
    sigma_train: Any,
) -> np.ndarray:
    """Compute ``[(Dsham-Dlow)_event-(Dsham-Dlow)_control]/sigma_train``."""

    arrays = np.broadcast_arrays(
        np.asarray(d_sham_event, dtype=np.float64),
        np.asarray(d_low_event, dtype=np.float64),
        np.asarray(d_sham_control, dtype=np.float64),
        np.asarray(d_low_control, dtype=np.float64),
        np.asarray(sigma_train, dtype=np.float64),
    )
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("q estimand inputs must be finite")
    sham_event, low_event, sham_control, low_control, sigma = arrays
    if np.any(sigma <= 0):
        raise ValueError("sigma_train must be strictly positive")
    q = ((sham_event - low_event) - (sham_control - low_control)) / sigma
    if not np.isfinite(q).all():
        raise ValueError("q estimand is nonfinite")
    return q


def holm_adjust(p_values: Any) -> np.ndarray:
    """Return Holm step-down family-wise-error adjusted p-values."""

    p = _finite_float_array(p_values, "p_values", ndim=1)
    if len(p) == 0 or np.any((p < 0) | (p > 1)):
        raise ValueError("p_values must be a nonempty vector in [0, 1]")
    order = np.argsort(p, kind="stable")
    sorted_p = p[order]
    multiplier = len(p) - np.arange(len(p))
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(sorted_p * multiplier))
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def holm_reject(p_values: Any, *, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(reject, adjusted_p)`` for the frozen Holm family."""

    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    adjusted = holm_adjust(p_values)
    return adjusted < alpha, adjusted


__all__ = [
    "DONOR_MATCHING_ALLOWED_FIELDS",
    "GateResult",
    "KNNCalibration",
    "KNNRetentionResult",
    "LogisticCVResult",
    "MATCHING_SUMMARY_NAMES",
    "N_CHANNELS",
    "OOD_FEATURE_DIM",
    "ReplayBatchPlan",
    "RobustStandardizer",
    "TierBPreflight",
    "aggregate_tier_b_preflight",
    "apply_robust_standardizer",
    "calibrate_loco_5nn",
    "caliper_distances",
    "classifier_ood_gate",
    "combine_ood_gates",
    "deterministic_event_thinning",
    "eleven_point_indices",
    "eleven_point_slices",
    "event_priority_sha256",
    "exact_replay_batch_plan",
    "fit_robust_standardizer",
    "fit_matching_standardizer",
    "fit_ood_standardizer",
    "fixed_grouped_logistic_auc",
    "grouped_bootstrap_auc",
    "holm_adjust",
    "holm_reject",
    "knn_distances_to_reference",
    "knn_retention_gate",
    "matching_summaries",
    "matching_support_gate",
    "neighbor_row_identity_gate",
    "ood_diagnostic_features",
    "q_estimand",
    "replay_gate",
    "select_donor_matches",
    "selfswap_gate",
    "sham_artifact_gate",
    "standardized_mean_differences",
    "validate_donor_matching_fields",
]
