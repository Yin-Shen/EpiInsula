from __future__ import annotations

import numpy as np

from src.deepis_direct.genomic_resampling import (
    block_sufficient_statistics,
    bootstrap_pearson,
    chromosome_stratified_draws,
    make_gap_aware_blocks,
    pearson_from_sufficient_statistics,
)


def _example_loci() -> tuple[np.ndarray, np.ndarray]:
    # chr0 contains a 40 kb gap; chr1 is contiguous.
    chrom = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int16)
    pos = np.array([0, 10_000, 20_000, 60_000, 70_000,
                    0, 10_000, 20_000, 30_000], dtype=np.int64)
    return chrom, pos


def test_blocks_never_cross_gap_or_chromosome() -> None:
    chrom, pos = _example_loci()
    blocks = make_gap_aware_blocks(chrom, pos, block_bins=3)
    for block in blocks:
        assert np.unique(chrom[block.indices]).tolist() == [block.chrom]
        if len(block.indices) > 1:
            assert np.all(np.diff(np.sort(pos[block.indices])) == 10_000)
    # chr0 contiguous run lengths 3 and 2; chr1 blocks 3 and 1.
    assert [block.n_bins for block in blocks] == [3, 2, 3, 1]


def test_draws_preserve_per_chromosome_block_counts_and_are_shareable() -> None:
    chrom, pos = _example_loci()
    blocks = make_gap_aware_blocks(chrom, pos, block_bins=3)
    draws = chromosome_stratified_draws(blocks, n_boot=25, seed=7)
    assert draws.shape == (25, 4)
    block_chrom = np.array([block.chrom for block in blocks])
    for draw in draws:
        unique, counts = np.unique(block_chrom[draw], return_counts=True)
        assert dict(zip(unique, counts)) == {0: 2, 1: 2}
    np.testing.assert_array_equal(
        draws, chromosome_stratified_draws(blocks, n_boot=25, seed=7)
    )


def test_sufficient_statistics_match_direct_pearson() -> None:
    chrom, pos = _example_loci()
    blocks = make_gap_aware_blocks(chrom, pos, block_bins=3)
    x = np.array([0.2, 0.4, 0.1, 1.0, 1.1, -0.4, 0.3, 0.8, 0.2])
    y = np.array([0.0, 0.5, 0.2, 0.8, 1.4, -0.2, 0.1, 0.9, 0.5])
    stats = block_sufficient_statistics(x, y, blocks).sum(axis=0)
    observed = float(pearson_from_sufficient_statistics(stats))
    expected = float(np.corrcoef(x, y)[0, 1])
    assert abs(observed - expected) < 1e-12


def test_bootstrap_uses_same_draw_for_paired_conditions() -> None:
    chrom, pos = _example_loci()
    blocks = make_gap_aware_blocks(chrom, pos, block_bins=2)
    draws = chromosome_stratified_draws(blocks, n_boot=20, seed=11)
    y = np.arange(len(chrom), dtype=np.float64)
    full = y + np.array([0, 0.1, -0.1, 0.2, 0, 0.1, 0, -0.1, 0.2])
    condition = y[::-1]
    full_draws = bootstrap_pearson(full, y, blocks, draws)
    condition_draws = bootstrap_pearson(condition, y, blocks, draws)
    assert full_draws.shape == condition_draws.shape == (20,)
    assert np.isfinite(full_draws - condition_draws).all()

