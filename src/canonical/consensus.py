"""Canonical cross-cell consensus M0.

M0(locus) = mean over SOURCE cells of raw true IS.
  * test role  : full source mean; target excluded by construction; a test locus is
                 included iff present in ALL source cells (count == n_source).
  * train/val  : leave-one-out within the source cells (exclude the querying row's own y).

Promotes (and locks) the consensus logic previously in
mapping_transfer/residual_data.py:build_consensus/apply_consensus, with the stricter
"present in all source cells" rule enforced for the test set.
"""
from __future__ import annotations

import numpy as np

# > any hg38 chromosome length (chr1 ~= 248.96 Mb); guarantees a collision-free
# (chrom_id, sample_pos) -> single-int locus key.
_POS_OFFSET = np.int64(300_000_000)


def locus_key(chrom_id, sample_pos) -> np.ndarray:
    """Collision-free int64 key for a (chrom_id, sample_pos) locus."""
    chrom_id = np.asarray(chrom_id, np.int64)
    sample_pos = np.asarray(sample_pos, np.int64)
    if sample_pos.size and sample_pos.max() >= _POS_OFFSET:
        raise ValueError("sample_pos exceeds _POS_OFFSET; widen the offset")
    return chrom_id * _POS_OFFSET + sample_pos


def build_consensus(keys, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group source rows by locus. Returns (uniq_keys_sorted, counts, sum_y)."""
    keys = np.asarray(keys, np.int64)
    y = np.asarray(y, np.float64)
    if keys.size == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float64)
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    ys = y[order]
    uniq, start = np.unique(ks, return_index=True)
    counts = np.diff(np.append(start, ks.size)).astype(np.int64)
    sum_y = np.add.reduceat(ys, start)
    return uniq, counts, sum_y


def _lookup(uniq, query_keys):
    q = np.asarray(query_keys, np.int64)
    if uniq.size == 0:
        return q, np.zeros(q.shape, np.int64), np.zeros(q.shape, bool)
    j = np.searchsorted(uniq, q)
    jc = np.clip(j, 0, uniq.size - 1)
    found = uniq[jc] == q
    return q, jc, found


def m0_full(uniq, counts, sum_y, query_keys, n_source: int):
    """Test-role M0: full source mean; valid iff locus present in ALL source cells."""
    _, jc, found = _lookup(uniq, query_keys)
    valid = found & (counts[jc] == int(n_source))
    m0 = np.full(np.asarray(query_keys).shape, np.nan, np.float64)
    m0[valid] = sum_y[jc][valid] / counts[jc][valid]
    return m0, valid


def m0_loo(uniq, counts, sum_y, query_keys, query_y, min_others: int = 1):
    """Train/val-role M0: leave-one-out source mean (exclude the querying row's own y).

    Assumes each source cell contributes at most one row per locus (true for our grid),
    so subtracting the querying row's y removes exactly that cell's contribution.
    """
    yq = np.asarray(query_y, np.float64)
    _, jc, found = _lookup(uniq, query_keys)
    denom = counts[jc] - 1
    valid = found & (denom >= int(min_others))
    m0 = np.full(np.asarray(query_keys).shape, np.nan, np.float64)
    safe = denom.copy()
    safe[~valid] = 1
    m0_all = (sum_y[jc] - yq) / safe
    m0[valid] = m0_all[valid]
    return m0, valid


def target_test_arrays(cols: dict, target: str, chrom_split_ids: dict, cell_map: dict):
    """Assemble a LOCO target cell's TEST-set arrays under the canonical M0.

    cols: dict of equal-length 1D arrays with keys y, cell, chrom, pos (from
          src.canonical.data.load_columns).
    Returns dict with chrom, pos, y, m0 for the target's test bins where M0 is valid
    (locus present in all source cells). target labels are NOT used to build M0.
    """
    from src.canonical.splits import source_cells

    y = cols["y"]; cell = cols["cell"]; chrom = cols["chrom"]; pos = cols["pos"]
    target_id = int(cell_map[target])
    src = source_cells(target)
    src_ids = np.array([int(cell_map[c]) for c in src], dtype=np.int64)
    test_ids = np.array(sorted(int(x) for x in chrom_split_ids["test"]), dtype=np.int64)

    is_test_chrom = np.isin(chrom, test_ids)
    src_mask = np.isin(cell, src_ids) & is_test_chrom
    tgt_mask = (cell == target_id) & is_test_chrom

    uniq, counts, sum_y = build_consensus(
        locus_key(chrom[src_mask], pos[src_mask]), y[src_mask]
    )
    # defensive: no source locus may have more than n_source contributors (one row per source
    # cell). A violation means duplicate rows would spoof the count==n_source 'all-source' rule.
    if counts.size and int(counts.max()) > len(src):
        raise AssertionError(
            f"source locus with {int(counts.max())} contributors > n_source={len(src)} "
            f"(duplicate rows?); M0 'present-in-all-source' rule would be unsafe")
    q_keys = locus_key(chrom[tgt_mask], pos[tgt_mask])
    m0, valid = m0_full(uniq, counts, sum_y, q_keys, n_source=len(src))

    return {
        "chrom": chrom[tgt_mask][valid],
        "pos": pos[tgt_mask][valid],
        "y": y[tgt_mask][valid].astype(np.float64),
        "m0": m0[valid],
        "n_target_test": int(tgt_mask.sum()),
        "n_valid": int(valid.sum()),
        "source_cells": list(src),
    }
