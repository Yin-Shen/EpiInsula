"""Pure, outcome-blind primitives for the frozen C08-X Tier-A design.

This module has no filesystem, checkpoint, HDF5, plotting, or command-line
entry point.  It implements only deterministic transformations specified in
``clean_c08x_biology_design.md``.  Formal consumers remain responsible for
hash/provenance gates and for keeping C08-X post-outcome exploratory.

Coordinates are always zero-based 10-kb bin starts.  Intervals are half-open.
Arrays held by public schema containers are normalized to explicit NumPy
dtypes and made read-only so a consumer cannot silently mutate a frozen
intermediate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


BIN_SIZE_BP = 10_000
VALLEY_FLANK_BINS = 5
BOUNDARY_TOLERANCE_BP = 10_000
BLACKLIST_EXPANSION_BP = 50_000
LONG_NULL_SEGMENT_BINS = 400
CIRCULAR_MIN_ABS_OFFSET_BINS = 200
CIRCULAR_SHIFT_DRAWS = 2_000
CIRCULAR_SHIFT_SEED = 27_012_026
BOOTSTRAP_DRAWS = 2_000
BOOTSTRAP_BLOCK_BINS = 200
BOOTSTRAP_SEED = 27_012_027

N_CHANNELS = 6
ATAC_CHANNEL = 0
CTCF_CHANNEL = 1
HISTONE_CHANNELS = (2, 3, 4)
RAD21_CHANNEL = 5
CENTER_SIGNAL_START = 995
CENTER_SIGNAL_STOP = 1005

STRONG = "Strong"
WEAK = "Weak"
EVENT_LABELS = frozenset((STRONG, WEAK))

STATUS_IGNORED = np.int8(-1)
STATUS_FALSE_POSITIVE = np.int8(0)
STATUS_TRUE_POSITIVE = np.int8(1)

STATE_NEITHER = np.int8(0)
STATE_CTCF_ONLY = np.int8(1)
STATE_RAD21_ONLY = np.int8(2)
STATE_BOTH = np.int8(3)
STATE_NAMES = ("neither", "ctcf_only", "rad21_only", "both")


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.ascontiguousarray(array)
    result.setflags(write=False)
    return result


def _integer_1d(
    value: object,
    name: str,
    *,
    nonnegative: bool = False,
) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        return np.empty(0, dtype=np.int64)
    if array.dtype.kind not in "iu" or array.dtype.kind == "b":
        raise TypeError(f"{name} must contain exact integers, not {array.dtype}")
    if array.dtype.kind == "u" and int(array.max()) > np.iinfo(np.int64).max:
        raise OverflowError(f"{name} contains values outside int64")
    result = array.astype(np.int64, copy=True)
    if nonnegative and np.any(result < 0):
        raise ValueError(f"{name} must be nonnegative")
    return result


def _integer_scalar(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _float_1d(value: object, name: str, *, finite: bool = True) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.dtype.kind not in "iuf" or array.dtype.kind == "b":
        raise TypeError(f"{name} must be real numeric")
    result = array.astype(np.float64, copy=True)
    if finite and not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _finite_float_nd(value: object, name: str, ndim: int) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if array.dtype.kind not in "iuf" or array.dtype.kind == "b":
        raise TypeError(f"{name} must be real numeric")
    result = array.astype(np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _validated_coordinates(
    chrom: object,
    pos: object,
    *,
    require_sorted: bool = True,
    require_grid: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    chromosomes = _integer_1d(chrom, "chrom", nonnegative=True)
    positions = _integer_1d(pos, "pos", nonnegative=True)
    if len(chromosomes) != len(positions):
        raise ValueError("chrom and pos must have equal length")
    if require_grid and np.any(positions % BIN_SIZE_BP != 0):
        raise ValueError("pos values must be aligned 10-kb bin starts")
    if len(positions) > 1:
        duplicate = (chromosomes[1:] == chromosomes[:-1]) & (
            positions[1:] == positions[:-1]
        )
        if require_sorted:
            backwards = (chromosomes[1:] < chromosomes[:-1]) | (
                (chromosomes[1:] == chromosomes[:-1])
                & (positions[1:] < positions[:-1])
            )
            if np.any(backwards):
                raise ValueError("coordinates must be sorted by (chrom, pos)")
            if np.any(duplicate):
                raise ValueError("duplicate (chrom, pos) coordinates are not allowed")
        else:
            order = np.lexsort((positions, chromosomes))
            sorted_chrom = chromosomes[order]
            sorted_pos = positions[order]
            if np.any(
                (sorted_chrom[1:] == sorted_chrom[:-1])
                & (sorted_pos[1:] == sorted_pos[:-1])
            ):
                raise ValueError("duplicate (chrom, pos) coordinates are not allowed")
    return chromosomes, positions


@dataclass(frozen=True)
class CoordinateDomain:
    """Sorted, unique formal row coordinates."""

    chrom: np.ndarray
    pos: np.ndarray

    def __post_init__(self) -> None:
        chrom, pos = _validated_coordinates(self.chrom, self.pos)
        object.__setattr__(self, "chrom", _readonly(chrom))
        object.__setattr__(self, "pos", _readonly(pos))

    def __len__(self) -> int:
        return int(len(self.pos))


@dataclass(frozen=True)
class BlacklistIntervals:
    """Unexpanded half-open blacklist intervals."""

    chrom: np.ndarray
    start: np.ndarray
    end: np.ndarray

    def __post_init__(self) -> None:
        chrom = _integer_1d(self.chrom, "blacklist chrom", nonnegative=True)
        start = _integer_1d(self.start, "blacklist start", nonnegative=True)
        end = _integer_1d(self.end, "blacklist end", nonnegative=True)
        if not (len(chrom) == len(start) == len(end)):
            raise ValueError("blacklist chrom/start/end must have equal length")
        if np.any(end <= start):
            raise ValueError("blacklist intervals must have end > start")
        object.__setattr__(self, "chrom", _readonly(chrom))
        object.__setattr__(self, "start", _readonly(start))
        object.__setattr__(self, "end", _readonly(end))


@dataclass(frozen=True)
class BoundaryEvents:
    """Deduplicated Strong/Weak events on the formal 10-kb grid."""

    chrom: np.ndarray
    pos: np.ndarray
    label: np.ndarray
    strength: np.ndarray

    def __post_init__(self) -> None:
        chrom, pos = _validated_coordinates(self.chrom, self.pos)
        labels_raw = np.asarray(self.label)
        if labels_raw.ndim != 1 or len(labels_raw) != len(pos):
            raise ValueError("label must be one-dimensional and align with coordinates")
        labels_list: list[str] = []
        for item in labels_raw.tolist():
            if not isinstance(item, str) or item not in EVENT_LABELS:
                raise ValueError("labels must be exactly 'Strong' or 'Weak'")
            labels_list.append(item)
        labels = np.asarray(labels_list, dtype="U6")
        strength = _float_1d(self.strength, "strength")
        if len(strength) != len(pos):
            raise ValueError("strength must align with coordinates")
        object.__setattr__(self, "chrom", _readonly(chrom))
        object.__setattr__(self, "pos", _readonly(pos))
        object.__setattr__(self, "label", _readonly(labels))
        object.__setattr__(self, "strength", _readonly(strength))

    def __len__(self) -> int:
        return int(len(self.pos))


@dataclass(frozen=True)
class CandidateSet:
    """Coordinate-sorted local-maxima candidates with finite valley scores."""

    chrom: np.ndarray
    pos: np.ndarray
    score: np.ndarray

    def __post_init__(self) -> None:
        chrom, pos = _validated_coordinates(self.chrom, self.pos)
        score = _float_1d(self.score, "candidate score")
        if len(score) != len(pos):
            raise ValueError("candidate score must align with coordinates")
        object.__setattr__(self, "chrom", _readonly(chrom))
        object.__setattr__(self, "pos", _readonly(pos))
        object.__setattr__(self, "score", _readonly(score))

    def __len__(self) -> int:
        return int(len(self.pos))


@dataclass(frozen=True)
class ContiguousSegment:
    """Half-open row-index segment on one chromosome."""

    chrom: int
    start_index: int
    stop_index: int
    start_pos: int
    stop_pos: int

    @property
    def n_bins(self) -> int:
        return int(self.stop_index - self.start_index)


@dataclass(frozen=True)
class GapBlock:
    """One bootstrap block that never crosses a chromosome or coordinate gap."""

    chrom: int
    start_pos: int
    stop_pos: int
    indices: np.ndarray

    def __post_init__(self) -> None:
        indices = _integer_1d(self.indices, "block indices", nonnegative=True)
        if len(indices) == 0 or (len(indices) > 1 and not np.all(np.diff(indices) == 1)):
            raise ValueError("block indices must be nonempty and consecutive")
        object.__setattr__(self, "indices", _readonly(indices))

    @property
    def n_bins(self) -> int:
        return int(len(self.indices))


@dataclass(frozen=True)
class EventAPResult:
    """Ranked one-to-one Strong-event AP result."""

    ap: float
    n_strong: int
    n_true_positive: int
    n_false_positive: int
    n_ignored: int
    ranked_candidate_index: np.ndarray
    status: np.ndarray
    matched_event_index: np.ndarray
    precision_at_true_positive: np.ndarray


@dataclass(frozen=True)
class WeightedEventAPResult:
    """Exact integer-replication event AP with per-rank copy diagnostics."""

    ap: float
    strong_event_weight: int
    true_positive_weight: int
    false_positive_weight: int
    ignored_weight: int
    ranked_candidate_index: np.ndarray
    true_positive_by_rank: np.ndarray
    false_positive_by_rank: np.ndarray
    ignored_by_rank: np.ndarray
    first_matched_event_index: np.ndarray
    remaining_event_capacity: np.ndarray
    precision_at_true_positive: np.ndarray


@dataclass(frozen=True)
class AbsoluteLocalizationSummary:
    """Frozen 4-cell x 3-seed absolute-localization panel test."""

    observed_panel_mean: float
    null_panel_mean: np.ndarray
    empirical_p_one_sided: float
    seed_panel_mean: np.ndarray
    seed_null_median: np.ndarray
    seed_agreement: np.ndarray
    n_seed_agree: int
    passed: bool


@dataclass(frozen=True)
class FoldTrainECDF:
    """Six per-channel ECDF references fitted on outer-training rows only."""

    sorted_train: np.ndarray

    def __post_init__(self) -> None:
        values = _finite_float_nd(self.sorted_train, "sorted_train", 2)
        if values.shape[0] == 0 or values.shape[1] != N_CHANNELS:
            raise ValueError("sorted_train must have shape (n_train>0, 6)")
        if np.any(np.diff(values, axis=0) < 0):
            raise ValueError("each sorted_train channel must be nondecreasing")
        object.__setattr__(self, "sorted_train", _readonly(values))

    @property
    def n_train(self) -> int:
        return int(self.sorted_train.shape[0])

    def transform(self, values: object) -> np.ndarray:
        """Apply the frozen midrank ECDF: ``(< + 0.5 ==) / n``."""

        test = _finite_float_nd(values, "values", 2)
        if test.shape[1] != N_CHANNELS:
            raise ValueError("values must have exactly six channels")
        ranks = np.empty(test.shape, dtype=np.float64)
        for channel in range(N_CHANNELS):
            reference = self.sorted_train[:, channel]
            less = np.searchsorted(reference, test[:, channel], side="left")
            less_or_equal = np.searchsorted(reference, test[:, channel], side="right")
            ranks[:, channel] = (
                less + 0.5 * (less_or_equal - less)
            ) / self.n_train
        return ranks


@dataclass(frozen=True)
class ContextCovariates:
    state_code: np.ndarray
    state_name: np.ndarray
    atac_rank: np.ndarray
    histone_context: np.ndarray


@dataclass(frozen=True)
class ContextDesignMatrix:
    matrix: np.ndarray
    columns: tuple[str, ...]
    state_code: np.ndarray
    official_strength_z: np.ndarray
    fixed_effect_reference: tuple[str, int]


@dataclass(frozen=True)
class EventAdvantage:
    seedwise: np.ndarray
    mean: np.ndarray


def map_boundary_calls_to_bins(
    chrom: object,
    start: object,
    end: object,
    label: object,
    strength: object,
) -> BoundaryEvents:
    """Map BED calls to 10-kb bins and apply the frozen duplicate rule.

    When calls collide, Strong takes precedence.  The retained strength is the
    maximum finite strength among calls in that retained class.  A selected
    class with no finite strength is rejected rather than silently imputed.
    """

    chromosomes = _integer_1d(chrom, "chrom", nonnegative=True)
    starts = _integer_1d(start, "start", nonnegative=True)
    ends = _integer_1d(end, "end", nonnegative=True)
    strengths = _float_1d(strength, "strength", finite=False)
    labels_raw = np.asarray(label)
    n = len(chromosomes)
    if not (len(starts) == len(ends) == len(strengths) == n):
        raise ValueError("chrom/start/end/label/strength must have equal length")
    if labels_raw.ndim != 1 or len(labels_raw) != n:
        raise ValueError("label must be one-dimensional and align with calls")
    if np.any(ends <= starts):
        raise ValueError("BED calls must have end > start")

    groups: dict[tuple[int, int], dict[str, list[float]]] = {}
    for index in range(n):
        item = labels_raw[index]
        if not isinstance(item, str) or item not in EVENT_LABELS:
            raise ValueError("labels must be exactly 'Strong' or 'Weak'")
        midpoint = int(starts[index]) + (int(ends[index]) - int(starts[index])) // 2
        bin_start = (midpoint // BIN_SIZE_BP) * BIN_SIZE_BP
        key = (int(chromosomes[index]), bin_start)
        groups.setdefault(key, {STRONG: [], WEAK: []})[item].append(float(strengths[index]))

    out_chrom: list[int] = []
    out_pos: list[int] = []
    out_label: list[str] = []
    out_strength: list[float] = []
    for (event_chrom, event_pos), by_class in sorted(groups.items()):
        selected = STRONG if by_class[STRONG] else WEAK
        finite_strength = [value for value in by_class[selected] if np.isfinite(value)]
        if not finite_strength:
            raise ValueError(
                f"retained {selected} class at ({event_chrom}, {event_pos}) has no finite strength"
            )
        out_chrom.append(event_chrom)
        out_pos.append(event_pos)
        out_label.append(selected)
        out_strength.append(max(finite_strength))
    return BoundaryEvents(
        chrom=np.asarray(out_chrom, dtype=np.int64),
        pos=np.asarray(out_pos, dtype=np.int64),
        label=np.asarray(out_label, dtype="U6"),
        strength=np.asarray(out_strength, dtype=np.float64),
    )


def display_bin_centers(pos: object) -> np.ndarray:
    """Return display-only bin centers without changing formal row keys."""

    positions = _integer_1d(pos, "pos", nonnegative=True)
    if np.any(positions % BIN_SIZE_BP != 0):
        raise ValueError("pos values must be aligned 10-kb bin starts")
    if len(positions) and int(positions.max()) > np.iinfo(np.int64).max - BIN_SIZE_BP // 2:
        raise OverflowError("display centers exceed int64")
    return positions + BIN_SIZE_BP // 2


def blacklist_keep_mask(
    chrom: object,
    pos: object,
    blacklist: BlacklistIntervals,
    *,
    expansion_bp: int = BLACKLIST_EXPANSION_BP,
) -> np.ndarray:
    """Keep rows not overlapping an exactly expanded blacklist interval.

    A formal row is ``[pos, pos+10,000)``.  A blacklist interval is expanded
    by ``expansion_bp`` on both sides, its start is clipped at zero, and overlap
    uses half-open semantics.
    """

    row_chrom, row_pos = _validated_coordinates(chrom, pos)
    expansion = _integer_scalar(expansion_bp, "expansion_bp", minimum=0)
    keep = np.ones(len(row_pos), dtype=bool)
    by_chrom: dict[int, list[tuple[int, int]]] = {}
    for item_chrom, item_start, item_end in zip(
        blacklist.chrom, blacklist.start, blacklist.end, strict=True
    ):
        expanded_start = max(0, int(item_start) - expansion)
        expanded_end = int(item_end) + expansion
        by_chrom.setdefault(int(item_chrom), []).append((expanded_start, expanded_end))
    for row_index, (item_chrom, row_start) in enumerate(
        zip(row_chrom, row_pos, strict=True)
    ):
        row_stop = int(row_start) + BIN_SIZE_BP
        for interval_start, interval_stop in by_chrom.get(int(item_chrom), ()):
            if int(row_start) < interval_stop and row_stop > interval_start:
                keep[row_index] = False
                break
    return keep


def common_coordinate_domain(
    cell_domains: Mapping[str, CoordinateDomain],
    *,
    blacklist: BlacklistIntervals | None = None,
    expansion_bp: int = BLACKLIST_EXPANSION_BP,
) -> CoordinateDomain:
    """Intersect valid formal OOF row keys across every supplied cell."""

    if not isinstance(cell_domains, Mapping) or not cell_domains:
        raise ValueError("cell_domains must be a nonempty mapping")
    key_sets: list[set[tuple[int, int]]] = []
    for cell, domain in cell_domains.items():
        if not isinstance(cell, str) or not cell:
            raise ValueError("cell-domain keys must be nonempty strings")
        if not isinstance(domain, CoordinateDomain):
            raise TypeError("every cell domain must be a CoordinateDomain")
        key_sets.append(set(zip(domain.chrom.tolist(), domain.pos.tolist(), strict=True)))
    common = set.intersection(*key_sets)
    keys = sorted(common)
    result = CoordinateDomain(
        chrom=np.asarray([key[0] for key in keys], dtype=np.int64),
        pos=np.asarray([key[1] for key in keys], dtype=np.int64),
    )
    if blacklist is None or len(result) == 0:
        return result
    keep = blacklist_keep_mask(
        result.chrom, result.pos, blacklist, expansion_bp=expansion_bp
    )
    return CoordinateDomain(result.chrom[keep], result.pos[keep])


def contiguous_segments(
    chrom: object,
    pos: object,
    *,
    expected_step_bp: int = BIN_SIZE_BP,
    min_bins: int = 1,
) -> tuple[ContiguousSegment, ...]:
    """Split sorted coordinates at chromosomes and physical gaps."""

    chromosomes, positions = _validated_coordinates(chrom, pos)
    step = _integer_scalar(expected_step_bp, "expected_step_bp", minimum=1)
    minimum = _integer_scalar(min_bins, "min_bins", minimum=1)
    if len(positions) == 0:
        return ()
    cuts = np.flatnonzero(
        (chromosomes[1:] != chromosomes[:-1])
        | (positions[1:] - positions[:-1] != step)
    ) + 1
    starts = np.concatenate((np.asarray([0]), cuts))
    stops = np.concatenate((cuts, np.asarray([len(positions)])))
    segments: list[ContiguousSegment] = []
    for start_index, stop_index in zip(starts, stops, strict=True):
        start_i = int(start_index)
        stop_i = int(stop_index)
        if stop_i - start_i < minimum:
            continue
        segments.append(
            ContiguousSegment(
                chrom=int(chromosomes[start_i]),
                start_index=start_i,
                stop_index=stop_i,
                start_pos=int(positions[start_i]),
                stop_pos=int(positions[stop_i - 1]) + step,
            )
        )
    return tuple(segments)


def eligible_center_mask(
    chrom: object,
    pos: object,
    *,
    radius_bins: int = VALLEY_FLANK_BINS,
    min_segment_bins: int | None = None,
) -> np.ndarray:
    """Mark centers with a full contiguous ``2*radius+1`` window."""

    chromosomes, positions = _validated_coordinates(chrom, pos)
    radius = _integer_scalar(radius_bins, "radius_bins", minimum=0)
    required = 2 * radius + 1
    minimum = required if min_segment_bins is None else _integer_scalar(
        min_segment_bins, "min_segment_bins", minimum=required
    )
    mask = np.zeros(len(positions), dtype=bool)
    for segment in contiguous_segments(chromosomes, positions, min_bins=minimum):
        mask[segment.start_index + radius : segment.stop_index - radius] = True
    return mask


def scorable_coordinate_domain(
    domain: CoordinateDomain,
    *,
    radius_bins: int = VALLEY_FLANK_BINS,
    min_segment_bins: int | None = None,
) -> CoordinateDomain:
    mask = eligible_center_mask(
        domain.chrom,
        domain.pos,
        radius_bins=radius_bins,
        min_segment_bins=min_segment_bins,
    )
    return CoordinateDomain(domain.chrom[mask], domain.pos[mask])


def valley_depth(
    values: object,
    chrom: object,
    pos: object,
    *,
    flank_bins: int = VALLEY_FLANK_BINS,
) -> np.ndarray:
    """Compute the frozen unified valley depth within contiguous segments."""

    signal = _float_1d(values, "values")
    chromosomes, positions = _validated_coordinates(chrom, pos)
    if len(signal) != len(positions):
        raise ValueError("values must align with coordinates")
    flank = _integer_scalar(flank_bins, "flank_bins", minimum=1)
    result = np.full(len(signal), np.nan, dtype=np.float64)
    for segment in contiguous_segments(chromosomes, positions, min_bins=2 * flank + 1):
        segment_values = signal[segment.start_index : segment.stop_index]
        for relative in range(flank, len(segment_values) - flank):
            # Use literal five-bin means rather than prefix-sum subtraction:
            # the latter can lose precision after a long chromosome prefix and
            # needlessly alter an exact-tie plateau decision.
            left = segment_values[relative - flank : relative].mean(dtype=np.float64)
            right = segment_values[relative + 1 : relative + flank + 1].mean(
                dtype=np.float64
            )
            result[segment.start_index + relative] = min(left, right) - segment_values[relative]
    return result


def call_plateau_candidates(
    depth: object,
    chrom: object,
    pos: object,
) -> CandidateSet:
    """Call strict local maxima, collapsing exact plateaus to their midpoint."""

    score = _float_1d(depth, "depth", finite=False)
    if np.isinf(score).any():
        raise ValueError("depth may contain NaN at unscorable edges but not infinity")
    chromosomes, positions = _validated_coordinates(chrom, pos)
    if len(score) != len(positions):
        raise ValueError("depth must align with coordinates")
    chosen: list[int] = []
    for segment in contiguous_segments(chromosomes, positions):
        index = segment.start_index
        while index < segment.stop_index:
            if np.isnan(score[index]):
                index += 1
                continue
            plateau_stop = index + 1
            while (
                plateau_stop < segment.stop_index
                and np.isfinite(score[plateau_stop])
                and score[plateau_stop] == score[index]
            ):
                plateau_stop += 1
            has_neighbors = (
                index > segment.start_index
                and plateau_stop < segment.stop_index
                and np.isfinite(score[index - 1])
                and np.isfinite(score[plateau_stop])
            )
            if (
                has_neighbors
                and score[index] > score[index - 1]
                and score[index] > score[plateau_stop]
            ):
                # (length - 1) // 2 chooses the lower coordinate when even.
                chosen.append(index + (plateau_stop - index - 1) // 2)
            index = plateau_stop
    selected = np.asarray(chosen, dtype=np.int64)
    return CandidateSet(
        chrom=chromosomes[selected],
        pos=positions[selected],
        score=score[selected],
    )


def multiplicity_weighted_average_precision(
    status: object,
    candidate_multiplicity: object,
    strong_event_multiplicity: object,
) -> float:
    """Compute AP after exact integer replication of *fixed* ranked outcomes.

    Ignored candidates never enter a precision rank.  The implementation is
    deliberately expressed as replication semantics so all-one multiplicities
    are exactly identical to ordinary event AP.  This helper is appropriate
    only when matching status is already fixed and replication cannot change
    it.  Formal block-bootstrap event AP must use
    :func:`weighted_event_average_precision`, which rematches every copy.
    """

    outcomes = _integer_1d(status, "status")
    if np.any(~np.isin(outcomes, (STATUS_IGNORED, STATUS_FALSE_POSITIVE, STATUS_TRUE_POSITIVE))):
        raise ValueError("status values must be -1 (ignored), 0 (FP), or 1 (TP)")
    candidate_weight = _integer_1d(
        candidate_multiplicity, "candidate_multiplicity", nonnegative=True
    )
    event_weight = _integer_1d(
        strong_event_multiplicity, "strong_event_multiplicity", nonnegative=True
    )
    if len(candidate_weight) != len(outcomes):
        raise ValueError("candidate multiplicities must align with ranked status")
    denominator = sum(int(value) for value in event_weight)
    if denominator <= 0:
        raise ValueError("total Strong-event multiplicity must be positive")
    replicated_tp = sum(
        int(value) for value in candidate_weight[outcomes == STATUS_TRUE_POSITIVE]
    )
    if replicated_tp > denominator:
        raise ValueError("true-positive multiplicity exceeds Strong-event multiplicity")

    cumulative_tp = 0
    cumulative_rank = 0
    precision_sum = 0.0
    for outcome, multiplicity in zip(outcomes, candidate_weight, strict=True):
        weight = int(multiplicity)
        if outcome == STATUS_IGNORED or weight == 0:
            continue
        if outcome == STATUS_TRUE_POSITIVE:
            for copy_index in range(1, weight + 1):
                precision_sum += (cumulative_tp + copy_index) / (
                    cumulative_rank + copy_index
                )
            cumulative_tp += weight
        cumulative_rank += weight
    return float(precision_sum / denominator)


def weighted_event_average_precision(
    candidates: CandidateSet,
    events: BoundaryEvents,
    candidate_multiplicity: object,
    event_multiplicity: object,
    tolerance_bp: int = BOUNDARY_TOLERANCE_BP,
) -> WeightedEventAPResult:
    """Exact weighted event AP under integer bootstrap multiplicities.

    Candidates retain the fixed ``(-score, chrom, pos)`` order.  Each
    candidate is then repeated by its integer multiplicity, and every copy
    greedily consumes one unit of capacity from the nearest unmatched Strong
    event (ties go to the lower genomic coordinate).  Once all positive-weight
    Strong events in its tolerance neighbourhood are exhausted, later copies
    are false positives.  A copy near no positive-weight Strong event but at
    least one positive-weight Weak event is ignored.  Zero-weight candidates
    and events are absent, exactly as under literal resampling.
    """

    if not isinstance(candidates, CandidateSet) or not isinstance(events, BoundaryEvents):
        raise TypeError("candidates and events must use the strict C08-X schemas")
    tolerance = _integer_scalar(tolerance_bp, "tolerance_bp", minimum=0)
    candidate_weight = _integer_1d(
        candidate_multiplicity, "candidate_multiplicity", nonnegative=True
    )
    event_weight = _integer_1d(
        event_multiplicity, "event_multiplicity", nonnegative=True
    )
    if len(candidate_weight) != len(candidates):
        raise ValueError("candidate_multiplicity must align with candidates")
    if len(event_weight) != len(events):
        raise ValueError("event_multiplicity must align with all Strong and Weak events")

    strong_all = np.flatnonzero(events.label == STRONG).astype(np.int64)
    strong_active = strong_all[event_weight[strong_all] > 0]
    weak_all = np.flatnonzero(events.label == WEAK).astype(np.int64)
    weak_active = weak_all[event_weight[weak_all] > 0]
    denominator = sum(int(value) for value in event_weight[strong_all])
    if denominator <= 0:
        raise ValueError("total Strong-event multiplicity must be positive")

    capacity = event_weight.copy()
    rank_order = np.lexsort((candidates.pos, candidates.chrom, -candidates.score)).astype(
        np.int64
    )
    true_positive_by_rank = np.zeros(len(candidates), dtype=np.int64)
    false_positive_by_rank = np.zeros(len(candidates), dtype=np.int64)
    ignored_by_rank = np.zeros(len(candidates), dtype=np.int64)
    first_match = np.full(len(candidates), -1, dtype=np.int64)
    precision_at_tp: list[float] = []
    cumulative_tp = 0
    cumulative_rank = 0

    for rank, candidate_index in enumerate(rank_order):
        copies = int(candidate_weight[candidate_index])
        if copies == 0:
            continue
        candidate_chrom = candidates.chrom[candidate_index]
        candidate_pos = candidates.pos[candidate_index]
        strong_near = strong_active[
            (events.chrom[strong_active] == candidate_chrom)
            & (np.abs(events.pos[strong_active] - candidate_pos) <= tolerance)
        ]
        weak_near = weak_active[
            (events.chrom[weak_active] == candidate_chrom)
            & (np.abs(events.pos[weak_active] - candidate_pos) <= tolerance)
        ]
        for _ in range(copies):
            unmatched_near = strong_near[capacity[strong_near] > 0]
            if len(unmatched_near):
                distances = np.abs(events.pos[unmatched_near] - candidate_pos)
                local_order = np.lexsort((events.pos[unmatched_near], distances))
                selected_event = int(unmatched_near[local_order[0]])
                capacity[selected_event] -= 1
                if first_match[rank] < 0:
                    first_match[rank] = selected_event
                true_positive_by_rank[rank] += 1
                cumulative_tp += 1
                cumulative_rank += 1
                precision_at_tp.append(cumulative_tp / cumulative_rank)
            elif len(strong_near):
                # Positive-weight Strong capacity existed in the resample but
                # was consumed by this or a higher-ranked candidate.
                false_positive_by_rank[rank] += 1
                cumulative_rank += 1
            elif len(weak_near):
                ignored_by_rank[rank] += 1
            else:
                false_positive_by_rank[rank] += 1
                cumulative_rank += 1

    precision_sum = float(np.asarray(precision_at_tp, dtype=np.float64).sum())
    return WeightedEventAPResult(
        ap=float(precision_sum / denominator),
        strong_event_weight=denominator,
        true_positive_weight=int(true_positive_by_rank.sum(dtype=np.int64)),
        false_positive_weight=int(false_positive_by_rank.sum(dtype=np.int64)),
        ignored_weight=int(ignored_by_rank.sum(dtype=np.int64)),
        ranked_candidate_index=_readonly(rank_order),
        true_positive_by_rank=_readonly(true_positive_by_rank),
        false_positive_by_rank=_readonly(false_positive_by_rank),
        ignored_by_rank=_readonly(ignored_by_rank),
        first_matched_event_index=_readonly(first_match),
        remaining_event_capacity=_readonly(capacity),
        precision_at_true_positive=_readonly(
            np.asarray(precision_at_tp, dtype=np.float64)
        ),
    )


def event_average_precision(
    candidates: CandidateSet,
    events: BoundaryEvents,
    *,
    tolerance_bp: int = BOUNDARY_TOLERANCE_BP,
) -> EventAPResult:
    """Rank and greedily match candidates to Strong events one-to-one."""

    if not isinstance(candidates, CandidateSet) or not isinstance(events, BoundaryEvents):
        raise TypeError("candidates and events must use the strict C08-X schemas")
    weighted = weighted_event_average_precision(
        candidates,
        events,
        np.ones(len(candidates), dtype=np.int64),
        np.ones(len(events), dtype=np.int64),
        tolerance_bp=tolerance_bp,
    )
    status = np.full(len(candidates), STATUS_FALSE_POSITIVE, dtype=np.int8)
    status[weighted.true_positive_by_rank == 1] = STATUS_TRUE_POSITIVE
    status[weighted.ignored_by_rank == 1] = STATUS_IGNORED
    return EventAPResult(
        ap=weighted.ap,
        n_strong=weighted.strong_event_weight,
        n_true_positive=weighted.true_positive_weight,
        n_false_positive=weighted.false_positive_weight,
        n_ignored=weighted.ignored_weight,
        ranked_candidate_index=weighted.ranked_candidate_index,
        status=_readonly(status),
        matched_event_index=weighted.first_matched_event_index,
        precision_at_true_positive=weighted.precision_at_true_positive,
    )


def absolute_localization_panel_summary(
    observed_ap: object,
    null_ap: object,
) -> AbsoluteLocalizationSummary:
    """Apply the frozen 12-panel statistic, empirical p-value, and seed gate."""

    observed = _finite_float_nd(observed_ap, "observed_ap", 2)
    null = _finite_float_nd(null_ap, "null_ap", 3)
    if observed.shape != (4, 3):
        raise ValueError("observed_ap must have frozen shape (4 cells, 3 seeds)")
    if null.shape != (CIRCULAR_SHIFT_DRAWS, 4, 3):
        raise ValueError("null_ap must have frozen shape (2000 draws, 4 cells, 3 seeds)")
    if np.any((observed < 0) | (observed > 1)) or np.any((null < 0) | (null > 1)):
        raise ValueError("AP values must lie in [0, 1]")
    observed_panel = float(observed.mean())
    null_panel = null.mean(axis=(1, 2), dtype=np.float64)
    p_value = float(
        (1 + np.count_nonzero(null_panel >= observed_panel))
        / (CIRCULAR_SHIFT_DRAWS + 1)
    )
    seed_panel = observed.mean(axis=0, dtype=np.float64)
    seed_null = null.mean(axis=1, dtype=np.float64)
    seed_null_median = np.median(seed_null, axis=0)
    seed_agreement = seed_panel > seed_null_median
    n_agree = int(seed_agreement.sum())
    passed = bool(
        observed_panel > float(np.median(null_panel))
        and p_value < 0.05
        and n_agree >= 2
    )
    return AbsoluteLocalizationSummary(
        observed_panel_mean=observed_panel,
        null_panel_mean=_readonly(null_panel),
        empirical_p_one_sided=p_value,
        seed_panel_mean=_readonly(seed_panel),
        seed_null_median=_readonly(seed_null_median),
        seed_agreement=_readonly(seed_agreement),
        n_seed_agree=n_agree,
        passed=passed,
    )


def circular_shift_offsets(
    segment_lengths: object,
    *,
    n_draws: int = CIRCULAR_SHIFT_DRAWS,
    min_abs_offset_bins: int = CIRCULAR_MIN_ABS_OFFSET_BINS,
    seed: int = CIRCULAR_SHIFT_SEED,
) -> np.ndarray:
    """Draw valid modulo offsets for each long chromosome segment."""

    lengths = _integer_1d(segment_lengths, "segment_lengths", nonnegative=True)
    if len(lengths) == 0:
        raise ValueError("segment_lengths must be nonempty")
    draws = _integer_scalar(n_draws, "n_draws", minimum=1)
    minimum = _integer_scalar(min_abs_offset_bins, "min_abs_offset_bins", minimum=1)
    random_seed = _integer_scalar(seed, "seed", minimum=0)
    if np.any(lengths < 2 * minimum):
        raise ValueError("every segment must permit the requested absolute circular offset")
    rng = np.random.default_rng(random_seed)
    offsets = np.empty((draws, len(lengths)), dtype=np.int64)
    for segment_index, length in enumerate(lengths):
        # min(offset, length-offset) >= minimum, inclusive at both limits.
        offsets[:, segment_index] = rng.integers(
            minimum, int(length) - minimum + 1, size=draws
        )
    return offsets


def circular_shift_by_segments(
    values: object,
    segments: Sequence[ContiguousSegment],
    offsets: object,
) -> np.ndarray:
    """Apply one shared-offset vector to a one-dimensional row-aligned array."""

    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError("values must be one-dimensional")
    shift = _integer_1d(offsets, "offsets", nonnegative=True)
    if len(shift) != len(segments):
        raise ValueError("one offset is required per segment")
    result = array.copy()
    occupied: set[int] = set()
    for segment, offset in zip(segments, shift, strict=True):
        if not isinstance(segment, ContiguousSegment):
            raise TypeError("segments must contain ContiguousSegment values")
        indices = range(segment.start_index, segment.stop_index)
        if any(index in occupied for index in indices):
            raise ValueError("segments must not overlap")
        occupied.update(indices)
        result[segment.start_index : segment.stop_index] = np.roll(
            array[segment.start_index : segment.stop_index], int(offset) % segment.n_bins
        )
    return result


def gap_aware_blocks(
    chrom: object,
    pos: object,
    *,
    block_bins: int = BOOTSTRAP_BLOCK_BINS,
) -> tuple[GapBlock, ...]:
    """Partition every contiguous run into fixed-bin blocks plus a tail."""

    chromosomes, positions = _validated_coordinates(chrom, pos)
    width = _integer_scalar(block_bins, "block_bins", minimum=1)
    blocks: list[GapBlock] = []
    for segment in contiguous_segments(chromosomes, positions):
        for start_index in range(segment.start_index, segment.stop_index, width):
            stop_index = min(start_index + width, segment.stop_index)
            indices = np.arange(start_index, stop_index, dtype=np.int64)
            blocks.append(
                GapBlock(
                    chrom=segment.chrom,
                    start_pos=int(positions[start_index]),
                    stop_pos=int(positions[stop_index - 1]) + BIN_SIZE_BP,
                    indices=indices,
                )
            )
    return tuple(blocks)


def chromosome_stratified_block_multiplicities(
    blocks: Sequence[GapBlock],
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Draw per-block integer counts, preserving block count per chromosome."""

    if not blocks:
        raise ValueError("blocks must be nonempty")
    draws = _integer_scalar(n_draws, "n_draws", minimum=1)
    random_seed = _integer_scalar(seed, "seed", minimum=0)
    by_chrom: dict[int, list[int]] = {}
    for block_index, block in enumerate(blocks):
        if not isinstance(block, GapBlock):
            raise TypeError("blocks must contain GapBlock values")
        by_chrom.setdefault(int(block.chrom), []).append(block_index)
    rng = np.random.default_rng(random_seed)
    counts = np.zeros((draws, len(blocks)), dtype=np.int64)
    for chromosome in sorted(by_chrom):
        indices = np.asarray(by_chrom[chromosome], dtype=np.int64)
        chromosome_counts = rng.multinomial(
            len(indices), np.full(len(indices), 1.0 / len(indices)), size=draws
        )
        counts[:, indices] = chromosome_counts
    return counts


def row_multiplicities_from_blocks(
    blocks: Sequence[GapBlock],
    block_multiplicity: object,
    *,
    n_rows: int,
) -> np.ndarray:
    """Expand one or many block-count draws to row multiplicities."""

    row_count = _integer_scalar(n_rows, "n_rows", minimum=1)
    counts_raw = np.asarray(block_multiplicity)
    squeeze = counts_raw.ndim == 1
    if squeeze:
        counts_raw = counts_raw[None, :]
    if counts_raw.ndim != 2 or counts_raw.shape[1] != len(blocks):
        raise ValueError("block_multiplicity must have shape (draws, n_blocks)")
    if counts_raw.dtype.kind not in "iu" or counts_raw.dtype.kind == "b":
        raise TypeError("block_multiplicity must contain exact integers")
    counts = counts_raw.astype(np.int64, copy=True)
    if np.any(counts < 0):
        raise ValueError("block multiplicities must be nonnegative")
    output = np.zeros((len(counts), row_count), dtype=np.int64)
    occupied = np.zeros(row_count, dtype=bool)
    for block_index, block in enumerate(blocks):
        if np.any(block.indices >= row_count):
            raise IndexError("a block index exceeds n_rows")
        if np.any(occupied[block.indices]):
            raise ValueError("blocks must not overlap")
        occupied[block.indices] = True
        output[:, block.indices] = counts[:, block_index, None]
    return output[0] if squeeze else output


def center_10kb_signal(x_coarse: object) -> np.ndarray:
    """Average the exact formal ``995:1005`` center slice for six tracks."""

    array = _finite_float_nd(x_coarse, "x_coarse", 3)
    if array.shape[1] != N_CHANNELS or array.shape[2] < CENTER_SIGNAL_STOP:
        raise ValueError("x_coarse must have shape (rows, 6, bins>=1005)")
    return array[:, :, CENTER_SIGNAL_START:CENTER_SIGNAL_STOP].mean(
        axis=2, dtype=np.float64
    )


def fit_fold_train_ecdf(train_center_signal: object) -> FoldTrainECDF:
    """Fit six channel references using outer-training rows only."""

    train = _finite_float_nd(train_center_signal, "train_center_signal", 2)
    if train.shape[0] == 0 or train.shape[1] != N_CHANNELS:
        raise ValueError("train_center_signal must have shape (n_train>0, 6)")
    return FoldTrainECDF(np.sort(train, axis=0, kind="stable"))


def derive_context_covariates(ranks: object) -> ContextCovariates:
    """Derive frozen CTCF/RAD21 state, ATAC rank, and histone context."""

    rank = _finite_float_nd(ranks, "ranks", 2)
    if rank.shape[1] != N_CHANNELS:
        raise ValueError("ranks must have exactly six channels")
    if np.any((rank < 0) | (rank > 1)):
        raise ValueError("ranks must lie in [0, 1]")
    ctcf_high = rank[:, CTCF_CHANNEL] >= 0.75
    rad21_high = rank[:, RAD21_CHANNEL] >= 0.75
    state = np.zeros(len(rank), dtype=np.int8)
    state[ctcf_high & ~rad21_high] = STATE_CTCF_ONLY
    state[~ctcf_high & rad21_high] = STATE_RAD21_ONLY
    state[ctcf_high & rad21_high] = STATE_BOTH
    names = np.asarray([STATE_NAMES[int(item)] for item in state], dtype="U10")
    return ContextCovariates(
        state_code=_readonly(state),
        state_name=_readonly(names),
        atac_rank=_readonly(rank[:, ATAC_CHANNEL].copy()),
        histone_context=_readonly(rank[:, HISTONE_CHANNELS].mean(axis=1)),
    )


def event_advantage(
    d_y: object,
    d_b3: object,
    d_cnn_by_seed: object,
    sigma_train: object,
) -> EventAdvantage:
    """Compute frozen seedwise ``A_es`` and its three-seed mean."""

    target = _float_1d(d_y, "d_y")
    baseline = _float_1d(d_b3, "d_b3")
    cnn = _finite_float_nd(d_cnn_by_seed, "d_cnn_by_seed", 2)
    if cnn.shape != (len(target), 3) or len(baseline) != len(target):
        raise ValueError("d_b3 and three CNN seed columns must align with d_y")
    scale_raw = np.asarray(sigma_train)
    if scale_raw.ndim == 0:
        if scale_raw.dtype.kind not in "iuf" or scale_raw.dtype.kind == "b":
            raise TypeError("sigma_train must be real numeric")
        scale = np.full(len(target), float(scale_raw), dtype=np.float64)
    else:
        scale = _float_1d(scale_raw, "sigma_train")
        if len(scale) != len(target):
            raise ValueError("sigma_train must be scalar or align with events")
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("sigma_train must be finite and positive")
    baseline_error = np.abs(target - baseline) / scale
    cnn_error = np.abs(target[:, None] - cnn) / scale[:, None]
    seedwise = baseline_error[:, None] - cnn_error
    return EventAdvantage(
        seedwise=_readonly(seedwise),
        mean=_readonly(seedwise.mean(axis=1, dtype=np.float64)),
    )


def _string_vector(value: object, name: str, length: int) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1 or len(array) != length:
        raise ValueError(f"{name} must be one-dimensional and row-aligned")
    result: list[str] = []
    for item in array.tolist():
        if not isinstance(item, str) or not item:
            raise ValueError(f"{name} must contain nonempty strings")
        result.append(item)
    return np.asarray(result, dtype="U64")


def build_context_design_matrix(
    ranks: object,
    official_strength: object,
    d_y: object,
    sigma_train: object,
    cell: object,
    fold: object,
) -> ContextDesignMatrix:
    """Build the frozen adjusted-event model matrix.

    ``neither`` is the four-state reference and the lexicographically first
    ``(cell, fold)`` level is the fixed-effect reference.  Official strength is
    z-scored after ``log1p`` independently within cell using population SD.
    Undefined within-cell variance fails closed.
    """

    rank = _finite_float_nd(ranks, "ranks", 2)
    if rank.shape[1] != N_CHANNELS:
        raise ValueError("ranks must have exactly six channels")
    n_rows = rank.shape[0]
    strength = _float_1d(official_strength, "official_strength")
    target_depth = _float_1d(d_y, "d_y")
    if len(strength) != n_rows or len(target_depth) != n_rows:
        raise ValueError("strength and d_y must align with ranks")
    if np.any(strength < 0):
        raise ValueError("official_strength must be nonnegative for log1p")
    cells = _string_vector(cell, "cell", n_rows)
    folds = _integer_1d(fold, "fold", nonnegative=True)
    if len(folds) != n_rows:
        raise ValueError("fold must align with ranks")
    scale_raw = np.asarray(sigma_train)
    if scale_raw.ndim == 0:
        if scale_raw.dtype.kind not in "iuf" or scale_raw.dtype.kind == "b":
            raise TypeError("sigma_train must be real numeric")
        scale = np.full(n_rows, float(scale_raw), dtype=np.float64)
    else:
        scale = _float_1d(scale_raw, "sigma_train")
        if len(scale) != n_rows:
            raise ValueError("sigma_train must be scalar or row-aligned")
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("sigma_train must be finite and positive")

    # sigma_train is one statistic fitted on the corresponding cell/fold's
    # outer-training chromosomes, not an event-varying normalization.
    for level_cell, level_fold in sorted(set(zip(cells.tolist(), folds.tolist(), strict=True))):
        level_mask = (cells == level_cell) & (folds == level_fold)
        if not np.all(scale[level_mask] == scale[level_mask][0]):
            raise ValueError("sigma_train must be constant within each cell-by-fold level")

    covariates = derive_context_covariates(rank)
    log_strength = np.log1p(strength)
    strength_z = np.empty(n_rows, dtype=np.float64)
    for cell_name in sorted(set(cells.tolist())):
        mask = cells == cell_name
        standard_deviation = float(log_strength[mask].std(ddof=0))
        if not np.isfinite(standard_deviation) or standard_deviation <= 0:
            raise ValueError(
                f"within-cell log1p strength variance is undefined for {cell_name}"
            )
        strength_z[mask] = (
            log_strength[mask] - float(log_strength[mask].mean())
        ) / standard_deviation

    levels = sorted(set(zip(cells.tolist(), folds.tolist(), strict=True)))
    if not levels:
        raise ValueError("context model requires at least one row")
    reference = (str(levels[0][0]), int(levels[0][1]))
    columns = [
        "intercept",
        "state_ctcf_only",
        "state_rad21_only",
        "state_both",
        "official_strength_z",
        "d_y_over_sigma_train",
        "atac_rank",
        "histone_context",
    ]
    pieces = [
        np.ones(n_rows, dtype=np.float64),
        (covariates.state_code == STATE_CTCF_ONLY).astype(np.float64),
        (covariates.state_code == STATE_RAD21_ONLY).astype(np.float64),
        (covariates.state_code == STATE_BOTH).astype(np.float64),
        strength_z,
        target_depth / scale,
        covariates.atac_rank,
        covariates.histone_context,
    ]
    for level_cell, level_fold in levels[1:]:
        columns.append(f"fe[cell={level_cell},fold={int(level_fold)}]")
        pieces.append(((cells == level_cell) & (folds == level_fold)).astype(np.float64))
    matrix = np.column_stack(pieces).astype(np.float64, copy=False)
    if not np.isfinite(matrix).all():
        raise ValueError("context design matrix contains nonfinite values")
    return ContextDesignMatrix(
        matrix=_readonly(matrix),
        columns=tuple(columns),
        state_code=covariates.state_code,
        official_strength_z=_readonly(strength_z),
        fixed_effect_reference=reference,
    )


__all__ = [
    "AbsoluteLocalizationSummary",
    "BIN_SIZE_BP",
    "BLACKLIST_EXPANSION_BP",
    "BOOTSTRAP_BLOCK_BINS",
    "BOOTSTRAP_DRAWS",
    "BOOTSTRAP_SEED",
    "BoundaryEvents",
    "BlacklistIntervals",
    "CIRCULAR_SHIFT_DRAWS",
    "CIRCULAR_SHIFT_SEED",
    "CandidateSet",
    "ContextCovariates",
    "ContextDesignMatrix",
    "ContiguousSegment",
    "CoordinateDomain",
    "EventAPResult",
    "EventAdvantage",
    "FoldTrainECDF",
    "GapBlock",
    "WeightedEventAPResult",
    "STATE_BOTH",
    "STATE_CTCF_ONLY",
    "STATE_NEITHER",
    "STATE_RAD21_ONLY",
    "STATUS_FALSE_POSITIVE",
    "STATUS_IGNORED",
    "STATUS_TRUE_POSITIVE",
    "absolute_localization_panel_summary",
    "blacklist_keep_mask",
    "build_context_design_matrix",
    "call_plateau_candidates",
    "center_10kb_signal",
    "chromosome_stratified_block_multiplicities",
    "circular_shift_by_segments",
    "circular_shift_offsets",
    "common_coordinate_domain",
    "contiguous_segments",
    "derive_context_covariates",
    "display_bin_centers",
    "eligible_center_mask",
    "event_advantage",
    "event_average_precision",
    "fit_fold_train_ecdf",
    "gap_aware_blocks",
    "map_boundary_calls_to_bins",
    "multiplicity_weighted_average_precision",
    "row_multiplicities_from_blocks",
    "scorable_coordinate_domain",
    "valley_depth",
    "weighted_event_average_precision",
]
