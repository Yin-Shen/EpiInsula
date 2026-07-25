from __future__ import annotations

from scripts.deepis_direct.make_clean_baseline_manifest import command, expected_status
from scripts.deepis_direct.make_clean_outer_manifest import CELLS, FOLDS


def test_baseline_command_matrix_is_clean_and_complete(tmp_path) -> None:
    identities = []
    for fold, split in FOLDS.items():
        for cell in CELLS:
            identities.append((fold, cell))
            cmd = command(fold, cell, split)
            joined = " ".join(cmd)
            assert "--input-scaling train_robust" in joined
            assert "--input-source h5_float32" in joined
            assert f"--sub-dir clean_outer_baselines/fold{fold}" in joined
            assert cmd[-2:] == ["--cells", cell]
            assert expected_status(tmp_path / f"fold{fold}", cell, split) == "pending"
    assert len(identities) == 20
    assert len(set(identities)) == 20
