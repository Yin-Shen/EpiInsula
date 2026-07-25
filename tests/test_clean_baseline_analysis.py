from __future__ import annotations

import json

import numpy as np

import scripts.deepis_direct.analyze_clean_baseline_oof as analysis
from scripts.deepis_direct.make_clean_outer_manifest import CELLS, SEEDS


def fake_arrays(cell_shift: float = 0.0) -> dict:
    n = 60
    chrom = np.repeat(np.arange(3, dtype=np.int16), 20)
    pos = np.tile(np.arange(20, dtype=np.int64) * 10_000, 3)
    truth = np.sin(np.arange(n) / 5.0) + cell_shift
    main_seed = {
        seed: truth + 0.03 * (seed_i + 1) * np.cos(np.arange(n))
        for seed_i, seed in enumerate(SEEDS)
    }
    main_ensemble = np.mean([main_seed[seed] for seed in SEEDS], axis=0)
    return {
        "truth": truth,
        "chrom": chrom,
        "pos": pos,
        "main_seed": main_seed,
        "main_ensemble": main_ensemble,
        "baseline": {
            "B0_constant": np.full(n, truth.mean()),
            "B1_ridge_ctcf": truth + 0.25 * np.sin(np.arange(n)),
            "B2_ridge_all": truth + 0.18 * np.sin(np.arange(n)),
            "B3_xgboost": truth + 0.12 * np.sin(np.arange(n)),
        },
    }


def test_baseline_analysis_keeps_b0_pearson_undefined(monkeypatch) -> None:
    by_cell = {cell: fake_arrays(i * 0.1) for i, cell in enumerate(CELLS)}
    monkeypatch.setattr(analysis, "align_cell", lambda _main, cell: by_cell[cell])
    monkeypatch.setattr(analysis, "N_BOOT", 25)
    monkeypatch.setattr(analysis, "BLOCK_BINS", (2, 3))
    report, seed_rows, chrom_rows = analysis.analyze({})
    assert seed_rows and chrom_rows
    for cell in CELLS:
        assert np.isnan(report[cell]["baselines"]["B0_constant"]["pearson"])
        assert report[cell]["deep_ensemble"]["comparisons"]["B0_constant"][
            "pearson_deep_minus_baseline"
        ] is None
        assert report[cell]["deep_ensemble"]["comparisons"]["B3_xgboost"][
            "pearson_deep_minus_baseline"
        ] > 0
        assert set(report[cell]["paired_gap_aware_bootstrap"]) == {"2", "3"}
    safe = analysis.json_safe(report)
    json.dumps(safe, allow_nan=False)


def test_rmse_block_draws_match_direct_repeated_loci() -> None:
    arrays = fake_arrays()
    blocks = analysis.make_gap_aware_blocks(arrays["chrom"], arrays["pos"], 4)
    draws = analysis.chromosome_stratified_draws(blocks, 20, seed=5)
    pred, truth = arrays["baseline"]["B3_xgboost"], arrays["truth"]
    fast = analysis.rmse_draws(pred, truth, blocks, draws)
    direct = []
    for draw in draws:
        indices = np.concatenate([blocks[index].indices for index in draw])
        direct.append(np.sqrt(np.mean((pred[indices] - truth[indices]) ** 2)))
    np.testing.assert_allclose(fast, direct, rtol=0, atol=1e-15)
