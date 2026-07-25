from __future__ import annotations

import numpy as np

import scripts.deepis_direct.analyze_clean_outer_oof as analysis
from scripts.deepis_direct.make_clean_outer_manifest import CELLS, FOLDS, SEEDS


def fake_oof_data() -> dict:
    output = {}
    for fold, split in FOLDS.items():
        chromosome = split["test"][0]
        pos = np.arange(12, dtype=np.int64) * 10_000
        base = np.linspace(-1.0, 1.0, len(pos)) + fold * 0.05
        output[fold] = {}
        for cell_i, cell in enumerate(CELLS):
            truth = base + 0.15 * cell_i * np.sin(np.arange(len(pos)))
            runs = {}
            for seed_i, seed in enumerate(SEEDS):
                pred = truth + 0.04 * (seed_i + 1) * np.cos(np.arange(len(pos)) + cell_i)
                runs[seed] = {"pred_std": pred.copy(), "pred_raw": pred.copy()}
            output[fold][cell] = {
                "chrom": np.full(len(pos), chromosome, dtype=np.int16),
                "pos": pos.copy(),
                "y_std": truth.copy(),
                "y_raw": truth.copy(),
                "runs": runs,
                "ensemble_pred_std": np.mean([runs[s]["pred_std"] for s in SEEDS], axis=0),
                "ensemble_pred_raw": np.mean([runs[s]["pred_raw"] for s in SEEDS], axis=0),
            }
    return output


def test_clean_oof_analysis_pipeline_on_synthetic_data(monkeypatch) -> None:
    data = fake_oof_data()
    raw, raw_seed_rows, raw_chrom_rows = analysis.oof_raw_metrics(data)
    deviation, dev_seed_rows, dev_chrom_rows, combined = analysis.deviation_analysis(data)
    monkeypatch.setattr(analysis, "N_BOOT", 25)
    monkeypatch.setattr(analysis, "BLOCK_BINS", (2, 3))
    bootstrap = analysis.bootstrap_deviation(combined)
    decision = analysis.apply_kill_rule(deviation, bootstrap)

    assert set(raw) == set(CELLS)
    assert len(raw_seed_rows) == len(CELLS) * len(SEEDS)
    assert raw_chrom_rows and dev_chrom_rows and dev_seed_rows
    assert set(bootstrap) == {"2", "3"}
    assert isinstance(decision["pass_deviation_mainline"], bool)
    for cell in CELLS:
        assert raw[cell]["ensemble"]["pearson"] > 0.9
        assert deviation["combined"][cell]["n_common_oof"] == 60
        assert np.isfinite(
            deviation["combined"][cell]["ensemble"]["incremental_r2_vs_consensus"]
        )

