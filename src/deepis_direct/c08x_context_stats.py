"""Strict, outcome-blind Tier-A3 context statistics for frozen C08-X.

The module has no filesystem, RNG, formal-data, plotting, or result-writing
entry point.  Callers must provide a structurally validated event design,
unique event row IDs, preassigned 200-bin block IDs, and the already frozen
2,000-draw integer block-multiplicity matrix.  A response is never used to
construct, alter, or select bootstrap draws.

The adjusted ``both - neither`` contrast is exactly the ``state_both``
coefficient because ``neither`` is the frozen reference category.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


BOOTSTRAP_BLOCK_BINS = 200
BOOTSTRAP_DRAWS = 2_000
PRIMARY_ALPHA = 0.05
N_SEEDS = 3
N_CELLS = 4

BASE_CONTEXT_COLUMNS = (
    "intercept",
    "state_ctcf_only",
    "state_rad21_only",
    "state_both",
    "official_strength_z",
    "d_y_over_sigma_train",
    "atac_rank",
    "histone_context",
)
STATE_BOTH_COLUMN = "state_both"
STATE_NAMES = ("neither", "ctcf_only", "rad21_only", "both")


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.ascontiguousarray(array)
    result.setflags(write=False)
    return result


def _finite_float(value: object, name: str, ndim: int) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if raw.dtype.kind not in "iuf" or raw.dtype.kind == "b":
        raise TypeError(f"{name} must be real numeric")
    result = raw.astype(np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _integer_vector(value: object, name: str, *, nonnegative: bool = False) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if raw.dtype.kind not in "iu" or raw.dtype.kind == "b":
        raise TypeError(f"{name} must contain exact integers")
    if raw.dtype.kind == "u" and raw.size and int(raw.max()) > np.iinfo(np.int64).max:
        raise OverflowError(f"{name} contains an integer outside int64")
    result = raw.astype(np.int64, copy=True)
    if nonnegative and np.any(result < 0):
        raise ValueError(f"{name} must be nonnegative")
    return result


def _string_vector(value: object, name: str, length: int) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1 or len(raw) != length:
        raise ValueError(f"{name} must be one-dimensional and row-aligned")
    output: list[str] = []
    for item in raw.tolist():
        if not isinstance(item, str) or not item:
            raise ValueError(f"{name} must contain nonempty strings")
        output.append(item)
    return np.asarray(output, dtype=str)


def _unique_row_ids(value: object, length: int) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1 or len(raw) != length:
        raise ValueError("row_ids must be one-dimensional and row-aligned")
    keys: list[tuple[str, object]] = []
    normalized: np.ndarray
    if raw.dtype.kind in "iu" and raw.dtype.kind != "b":
        if raw.dtype.kind == "u" and raw.size and int(raw.max()) > np.iinfo(np.int64).max:
            raise OverflowError("row_ids contain an integer outside int64")
        normalized = raw.astype(np.int64, copy=True)
        keys = [("int", int(item)) for item in normalized.tolist()]
    elif raw.dtype.kind in "USO":
        values: list[str] = []
        for item in raw.tolist():
            if not isinstance(item, str) or not item:
                raise ValueError("string row_ids must be nonempty strings")
            values.append(item)
        normalized = np.asarray(values, dtype=str)
        keys = [("str", item) for item in values]
    else:
        raise TypeError("row_ids must contain exact integers or nonempty strings")
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate event row_ids are forbidden")
    return normalized


def _state_code_from_design(matrix: np.ndarray) -> np.ndarray:
    state_dummy = matrix[:, 1:4]
    if not np.all((state_dummy == 0.0) | (state_dummy == 1.0)):
        raise ValueError("context state columns must be exact 0/1 indicators")
    row_sum = state_dummy.sum(axis=1)
    if np.any(row_sum > 1.0):
        raise ValueError("context state indicators must be mutually exclusive")
    state = np.zeros(len(matrix), dtype=np.int8)
    active = row_sum == 1.0
    state[active] = np.argmax(state_dummy[active], axis=1).astype(np.int8) + 1
    observed = set(np.unique(state).tolist())
    if observed != {0, 1, 2, 3}:
        missing = [STATE_NAMES[index] for index in range(4) if index not in observed]
        raise ValueError(f"context design is missing required state levels: {missing}")
    return state


@dataclass(frozen=True)
class ValidatedContextDesign:
    """Frozen row-aligned design with exact cell-by-fold indicator columns."""

    matrix: np.ndarray
    columns: tuple[str, ...]
    cell: np.ndarray
    fold: np.ndarray
    row_ids: np.ndarray
    state_code: np.ndarray
    fixed_effect_reference: tuple[str, int]

    @property
    def n_rows(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def n_columns(self) -> int:
        return int(self.matrix.shape[1])


@dataclass(frozen=True)
class StrictLinearFit:
    """Full-rank OLS/WLS fit; no inferential covariance is implied."""

    coefficients: np.ndarray
    columns: tuple[str, ...]
    n_input_rows: int
    n_positive_rows: int
    integer_weight_sum: int
    rank: int
    condition_number: float
    weighted_residual_sum_squares: float


@dataclass(frozen=True)
class ContextBootstrapResult:
    """Observed adjusted contrast and shared-block bootstrap distribution."""

    point_estimate: float
    ci_low: float
    ci_high: float
    draw_contrasts: np.ndarray
    n_draws: int
    n_blocks: int


@dataclass(frozen=True)
class ContextContrastBreakdown:
    """Observed panel, three-seed, and four-cell adjusted contrasts."""

    point_estimate: float
    seedwise_contrasts: np.ndarray
    cell_names: tuple[str, ...]
    per_cell_contrasts: np.ndarray


@dataclass(frozen=True)
class ContextPrimaryGate:
    """Frozen Tier-A3 primary context decision."""

    passed: bool
    reasons: tuple[str, ...]
    metrics: Mapping[str, object]


@dataclass(frozen=True)
class HolmFamilyResult:
    """Fixed-cardinality Holm family in the caller's frozen input order."""

    raw_p: np.ndarray
    adjusted_p: np.ndarray
    reject: np.ndarray
    alpha: float


def validate_context_design(
    matrix: object,
    columns: Sequence[str],
    cell: object,
    fold: object,
    row_ids: object,
) -> ValidatedContextDesign:
    """Validate the exact adjusted-event design and cell-by-fold columns.

    Required column order is the eight frozen base columns followed by one
    indicator for every lexicographically sorted ``(cell, fold)`` level except
    the first reference level.  Indicator bytes are checked against row labels;
    column names alone are insufficient.
    """

    design = _finite_float(matrix, "matrix", 2)
    if design.shape[0] == 0:
        raise ValueError("context design must contain at least one event row")
    names = tuple(columns)
    if len(names) != design.shape[1] or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("columns must contain one nonempty name per design column")
    if len(set(names)) != len(names):
        raise ValueError("context design columns must be unique")
    if names[: len(BASE_CONTEXT_COLUMNS)] != BASE_CONTEXT_COLUMNS:
        raise ValueError("context design must begin with the exact frozen base columns")
    cells = _string_vector(cell, "cell", len(design))
    folds = _integer_vector(fold, "fold", nonnegative=True)
    if len(folds) != len(design):
        raise ValueError("fold must be row-aligned")
    unique_ids = _unique_row_ids(row_ids, len(design))
    levels = sorted(set(zip(cells.tolist(), folds.tolist(), strict=True)))
    if not levels:
        raise ValueError("context design has no cell-by-fold levels")
    reference = (str(levels[0][0]), int(levels[0][1]))
    expected_fe_names = tuple(
        f"fe[cell={level_cell},fold={int(level_fold)}]"
        for level_cell, level_fold in levels[1:]
    )
    expected_names = BASE_CONTEXT_COLUMNS + expected_fe_names
    if names != expected_names:
        raise ValueError(
            "context design columns do not match the fixed lexicographic cell-by-fold encoding"
        )
    if not np.array_equal(design[:, 0], np.ones(len(design), dtype=np.float64)):
        raise ValueError("the intercept column must be exactly one for every row")
    state_code = _state_code_from_design(design)
    for offset, (level_cell, level_fold) in enumerate(levels[1:], start=len(BASE_CONTEXT_COLUMNS)):
        expected = ((cells == level_cell) & (folds == level_fold)).astype(np.float64)
        if not np.array_equal(design[:, offset], expected):
            raise ValueError(
                f"fixed-effect column {names[offset]} does not equal its cell-by-fold indicator"
            )
    return ValidatedContextDesign(
        matrix=_readonly(design),
        columns=names,
        cell=_readonly(cells),
        fold=_readonly(folds),
        row_ids=_readonly(unique_ids),
        state_code=_readonly(state_code),
        fixed_effect_reference=reference,
    )


def _integer_multiplicities(value: object, n_rows: int) -> np.ndarray:
    weights = _integer_vector(value, "multiplicities", nonnegative=True)
    if weights.shape != (n_rows,):
        raise ValueError("multiplicities must align one-to-one with design rows")
    if not np.any(weights > 0):
        raise ValueError("multiplicities contain no positive-weight event rows")
    return weights


def fit_strict_ols_wls(
    response: object,
    design: ValidatedContextDesign,
    *,
    multiplicities: object | None = None,
) -> StrictLinearFit:
    """Fit strict full-rank OLS or integer-multiplicity WLS.

    Rows with zero multiplicity are physically excluded before state and rank
    checks.  Fractional, negative, all-zero, singular, or nonfinite inputs fail;
    no pseudoinverse coefficient is returned for a rank-deficient draw.
    """

    if not isinstance(design, ValidatedContextDesign):
        raise TypeError("design must be a ValidatedContextDesign")
    y = _finite_float(response, "response", 1)
    if y.shape != (design.n_rows,):
        raise ValueError("response must align one-to-one with design rows")
    weights = (
        np.ones(design.n_rows, dtype=np.int64)
        if multiplicities is None
        else _integer_multiplicities(multiplicities, design.n_rows)
    )
    positive = weights > 0
    x_positive = design.matrix[positive]
    y_positive = y[positive]
    weights_positive = weights[positive]
    observed_states = set(np.unique(design.state_code[positive]).tolist())
    if observed_states != {0, 1, 2, 3}:
        missing = [STATE_NAMES[index] for index in range(4) if index not in observed_states]
        raise ValueError(f"positive-weight rows are missing required state levels: {missing}")
    if len(x_positive) < design.n_columns:
        raise ValueError("positive-weight rows are fewer than context design columns")
    root_weight = np.sqrt(weights_positive.astype(np.float64))
    weighted_x = x_positive * root_weight[:, None]
    weighted_y = y_positive * root_weight
    singular_values = np.linalg.svd(weighted_x, compute_uv=False)
    if len(singular_values) != design.n_columns or singular_values[0] <= 0:
        raise ValueError("weighted context design is singular")
    tolerance = (
        np.finfo(np.float64).eps
        * max(weighted_x.shape)
        * float(singular_values[0])
    )
    rank = int(np.count_nonzero(singular_values > tolerance))
    if rank != design.n_columns:
        raise ValueError(
            f"weighted context design is not full rank: rank={rank}, columns={design.n_columns}"
        )
    coefficients, _, lstsq_rank, _ = np.linalg.lstsq(weighted_x, weighted_y, rcond=None)
    if int(lstsq_rank) != design.n_columns or not np.isfinite(coefficients).all():
        raise ValueError("strict weighted least squares did not return a finite full-rank fit")
    residual = y_positive - x_positive @ coefficients
    weighted_rss = float(np.dot(weights_positive, residual * residual))
    condition_number = float(singular_values[0] / singular_values[-1])
    return StrictLinearFit(
        coefficients=_readonly(coefficients.astype(np.float64, copy=False)),
        columns=design.columns,
        n_input_rows=design.n_rows,
        n_positive_rows=int(positive.sum()),
        integer_weight_sum=sum(int(value) for value in weights_positive.tolist()),
        rank=rank,
        condition_number=condition_number,
        weighted_residual_sum_squares=weighted_rss,
    )


def state_both_contrast_vector(columns: Sequence[str]) -> np.ndarray:
    """Return the exact adjusted ``both - neither`` coefficient vector."""

    names = tuple(columns)
    if names.count(STATE_BOTH_COLUMN) != 1:
        raise ValueError("context model must contain exactly one state_both column")
    contrast = np.zeros(len(names), dtype=np.float64)
    contrast[names.index(STATE_BOTH_COLUMN)] = 1.0
    return _readonly(contrast)


def state_both_coefficient(fit: StrictLinearFit) -> float:
    """Extract the adjusted ``both - neither`` contrast from a strict fit."""

    if not isinstance(fit, StrictLinearFit):
        raise TypeError("fit must be a StrictLinearFit")
    contrast = state_both_contrast_vector(fit.columns)
    value = float(np.dot(contrast, fit.coefficients))
    if not np.isfinite(value):
        raise ValueError("state_both contrast is nonfinite")
    return value


def _validate_block_bootstrap_inputs(
    event_block_ids: object,
    block_draw_multiplicities: object,
    *,
    n_rows: int,
    block_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(block_bins, (bool, np.bool_)) or not isinstance(block_bins, (int, np.integer)):
        raise TypeError("block_bins must be an integer")
    if int(block_bins) != BOOTSTRAP_BLOCK_BINS:
        raise ValueError("Tier A3 fixes shared bootstrap blocks at 200 bins")
    block_id = _integer_vector(event_block_ids, "event_block_ids", nonnegative=True)
    if block_id.shape != (n_rows,):
        raise ValueError("event_block_ids must align one-to-one with event rows")
    raw_draws = np.asarray(block_draw_multiplicities)
    if raw_draws.ndim != 2:
        raise ValueError("block_draw_multiplicities must be two-dimensional")
    if raw_draws.dtype.kind not in "iu" or raw_draws.dtype.kind == "b":
        raise TypeError("block_draw_multiplicities must contain exact integers")
    if raw_draws.shape[0] != BOOTSTRAP_DRAWS or raw_draws.shape[1] == 0:
        raise ValueError("Tier A3 requires a fixed 2000-by-n_blocks draw matrix")
    if raw_draws.dtype.kind == "u" and raw_draws.size and int(raw_draws.max()) > np.iinfo(np.int64).max:
        raise OverflowError("block_draw_multiplicities contain an integer outside int64")
    draws = raw_draws.astype(np.int64, copy=True)
    if np.any(draws < 0):
        raise ValueError("block_draw_multiplicities must be nonnegative")
    if block_id.size and int(block_id.max()) >= draws.shape[1]:
        raise IndexError("an event_block_id exceeds the fixed draw-matrix columns")
    return block_id, draws


def bootstrap_state_both_contrast(
    response: object,
    design: ValidatedContextDesign,
    event_block_ids: object,
    block_draw_multiplicities: object,
    *,
    block_bins: int = BOOTSTRAP_BLOCK_BINS,
) -> ContextBootstrapResult:
    """Apply caller-supplied shared block draws to the adjusted context model."""

    if not isinstance(design, ValidatedContextDesign):
        raise TypeError("design must be a ValidatedContextDesign")
    y = _finite_float(response, "response", 1)
    if y.shape != (design.n_rows,):
        raise ValueError("response must align with the context design")
    block_id, draws = _validate_block_bootstrap_inputs(
        event_block_ids,
        block_draw_multiplicities,
        n_rows=design.n_rows,
        block_bins=block_bins,
    )
    point = state_both_coefficient(fit_strict_ols_wls(y, design))
    contrasts = np.empty(BOOTSTRAP_DRAWS, dtype=np.float64)
    for draw_index in range(BOOTSTRAP_DRAWS):
        row_multiplicity = draws[draw_index, block_id]
        try:
            fit = fit_strict_ols_wls(y, design, multiplicities=row_multiplicity)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"bootstrap draw {draw_index} failed strict WLS: {exc}"
            ) from exc
        contrasts[draw_index] = state_both_coefficient(fit)
    if not np.isfinite(contrasts).all():
        raise ValueError("bootstrap state_both contrasts contain a nonfinite value")
    ci_low, ci_high = np.quantile(contrasts, (0.025, 0.975), method="linear")
    return ContextBootstrapResult(
        point_estimate=point,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        draw_contrasts=_readonly(contrasts),
        n_draws=BOOTSTRAP_DRAWS,
        n_blocks=int(draws.shape[1]),
    )


def _single_cell_design(
    design: ValidatedContextDesign,
    cell_name: str,
) -> tuple[ValidatedContextDesign, np.ndarray]:
    mask = design.cell == cell_name
    if not np.any(mask):
        raise ValueError(f"cell {cell_name} has no context rows")
    cells = design.cell[mask]
    folds = design.fold[mask]
    base = np.asarray(design.matrix[mask, : len(BASE_CONTEXT_COLUMNS)], dtype=np.float64)
    fold_levels = sorted(set(folds.tolist()))
    pieces = [base]
    columns = list(BASE_CONTEXT_COLUMNS)
    for fold_level in fold_levels[1:]:
        columns.append(f"fe[cell={cell_name},fold={int(fold_level)}]")
        pieces.append((folds == fold_level).astype(np.float64)[:, None])
    rebuilt = np.column_stack(pieces)
    subset = validate_context_design(
        rebuilt,
        columns,
        cells,
        folds,
        design.row_ids[mask],
    )
    return subset, mask


def context_contrast_breakdown(
    mean_response: object,
    seedwise_response: object,
    design: ValidatedContextDesign,
) -> ContextContrastBreakdown:
    """Compute panel, three-seed, and four-cell observed adjusted contrasts."""

    if not isinstance(design, ValidatedContextDesign):
        raise TypeError("design must be a ValidatedContextDesign")
    mean_y = _finite_float(mean_response, "mean_response", 1)
    seed_y = _finite_float(seedwise_response, "seedwise_response", 2)
    if mean_y.shape != (design.n_rows,) or seed_y.shape != (design.n_rows, N_SEEDS):
        raise ValueError("responses must align with rows and contain exactly three seed columns")
    cell_names = tuple(sorted(set(design.cell.tolist())))
    if len(cell_names) != N_CELLS:
        raise ValueError("Tier A3 primary breakdown requires exactly four cells")
    point = state_both_coefficient(fit_strict_ols_wls(mean_y, design))
    seedwise = np.asarray(
        [
            state_both_coefficient(fit_strict_ols_wls(seed_y[:, seed], design))
            for seed in range(N_SEEDS)
        ],
        dtype=np.float64,
    )
    per_cell = np.empty(N_CELLS, dtype=np.float64)
    for cell_index, cell_name in enumerate(cell_names):
        cell_design, mask = _single_cell_design(design, cell_name)
        per_cell[cell_index] = state_both_coefficient(
            fit_strict_ols_wls(mean_y[mask], cell_design)
        )
    return ContextContrastBreakdown(
        point_estimate=point,
        seedwise_contrasts=_readonly(seedwise),
        cell_names=cell_names,
        per_cell_contrasts=_readonly(per_cell),
    )


def primary_context_gate(
    *,
    point_estimate: float,
    ci_low: float,
    ci_high: float,
    seedwise_contrasts: object,
    per_cell_contrasts: object,
) -> ContextPrimaryGate:
    """Apply the frozen positive-point/CI/3-seed/3-of-4-cell primary gate."""

    scalar = np.asarray((point_estimate, ci_low, ci_high), dtype=np.float64)
    seedwise = _finite_float(seedwise_contrasts, "seedwise_contrasts", 1)
    per_cell = _finite_float(per_cell_contrasts, "per_cell_contrasts", 1)
    if not np.isfinite(scalar).all():
        raise ValueError("point estimate and bootstrap interval must be finite")
    reasons: list[str] = []
    if ci_low > ci_high:
        reasons.append("bootstrap interval endpoints are reversed")
    else:
        if point_estimate <= 0:
            reasons.append("adjusted state_both point estimate is not positive")
        if ci_low <= 0:
            reasons.append("bootstrap 95% interval is not wholly above zero")
    if seedwise.shape != (N_SEEDS,):
        reasons.append("exactly three seedwise contrasts are required")
    elif not np.all(seedwise > 0):
        reasons.append("all three seedwise contrasts must be positive")
    if per_cell.shape != (N_CELLS,):
        reasons.append("exactly four per-cell contrasts are required")
        positive_cells = int(np.count_nonzero(per_cell > 0))
    else:
        positive_cells = int(np.count_nonzero(per_cell > 0))
        if positive_cells < 3:
            reasons.append("fewer than three of four cell contrasts are positive")
    metrics = {
        "point_estimate": float(point_estimate),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "positive_seeds": int(np.count_nonzero(seedwise > 0)),
        "positive_cells": positive_cells,
    }
    return ContextPrimaryGate(
        passed=not reasons,
        reasons=tuple(reasons),
        metrics=metrics,
    )


def _holm_fixed(p_values: object, *, expected_size: int) -> HolmFamilyResult:
    raw_p = _finite_float(p_values, "p_values", 1)
    if raw_p.shape != (expected_size,):
        raise ValueError(f"Holm family must contain exactly {expected_size} planned tests")
    if np.any((raw_p < 0) | (raw_p > 1)):
        raise ValueError("Holm p-values must lie in [0, 1]")
    order = np.argsort(raw_p, kind="stable")
    sorted_p = raw_p[order]
    multipliers = expected_size - np.arange(expected_size)
    adjusted_sorted = np.minimum(
        1.0,
        np.maximum.accumulate(sorted_p * multipliers),
    )
    adjusted = np.empty(expected_size, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    reject = adjusted < PRIMARY_ALPHA
    return HolmFamilyResult(
        raw_p=_readonly(raw_p),
        adjusted_p=_readonly(adjusted),
        reject=_readonly(reject),
        alpha=PRIMARY_ALPHA,
    )


def holm_continuous_rank_terms(p_values: object) -> HolmFamilyResult:
    """Holm-adjust exactly the three frozen continuous-rank terms."""

    return _holm_fixed(p_values, expected_size=3)


def holm_cell_contrasts(p_values: object) -> HolmFamilyResult:
    """Holm-adjust exactly the four frozen cell-specific contrasts."""

    return _holm_fixed(p_values, expected_size=4)


__all__ = [
    "BASE_CONTEXT_COLUMNS",
    "BOOTSTRAP_BLOCK_BINS",
    "BOOTSTRAP_DRAWS",
    "ContextBootstrapResult",
    "ContextContrastBreakdown",
    "ContextPrimaryGate",
    "HolmFamilyResult",
    "N_CELLS",
    "N_SEEDS",
    "PRIMARY_ALPHA",
    "STATE_BOTH_COLUMN",
    "StrictLinearFit",
    "ValidatedContextDesign",
    "bootstrap_state_both_contrast",
    "context_contrast_breakdown",
    "fit_strict_ols_wls",
    "holm_cell_contrasts",
    "holm_continuous_rank_terms",
    "primary_context_gate",
    "state_both_coefficient",
    "state_both_contrast_vector",
    "validate_context_design",
]
