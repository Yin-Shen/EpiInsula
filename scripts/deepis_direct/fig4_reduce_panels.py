"""Reduce the interpretability probe outputs into the Fig 4 panel tables.

Three small tables are consumed by ``figures_v3_R/fig4_interp_clean.R``; this
script regenerates all three from the primary probe outputs so the panels are
reproducible from stored intermediates.

  panel A  results/deepis_direct/fig7/interp_distance_clean.csv
           Attribution-vs-distance profile.  Source: the per-fold profiles in
           figures/main_v3/fig4_data.json (written by figures_v3/fig4_attribution.py).
           Reported value is the mean over the 5 outer folds; the ribbon is
           mean +/- 2 * SEM (ddof=1) across folds.

  panel C  results/deepis_direct/fig7/dose_clean_ci.csv
           Dose-response of the predicted insulation score to scaling the central
           CTCF or RAD21 signal.  Source: the pooled per-locus dIS arrays in
           results/deepis_direct/fig7/interp_perlocus_<cell>.npz (written by
           interp_clean_recompute.py).  Reported value is the mean over pooled
           loci with its SEM (ddof=1).  The unperturbed point (factor = 1.0,
           dIS = 0 by construction) is inserted so each curve passes through the
           origin.

  panel D  results/deepis_direct/fig7/dissociation_clean.csv
           Necessity vs directional consistency for CTCF and RAD21.
           necessity      = mean |delta deviation-skill on removal| over the four
                            cell lines, taken from
                            results/deepis_direct/revision/channel_ablation_deviation.json
                            (written by analyze_channel_ablation_deviation.py).
           consistency    = fraction of cell lines whose dose-response is graded,
                            i.e. the response magnitude grows monotonically with
                            the size of the perturbation on both the reduction
                            branch (|dIS(0.0)| > |dIS(0.5)|) and the amplification
                            branch (|dIS(2.0)| > |dIS(1.5)|).

Panel B is not produced here; it is read directly from the channel-ablation
deviation table exported by export_tidy.py.

Usage: PYTHONPATH="$EPIINSULA_ROOT" python3 scripts/deepis_direct/fig4_reduce_panels.py
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("EPIINSULA_ROOT", Path(__file__).resolve().parents[2]))
FIG7 = ROOT / "results/deepis_direct/fig7"
ATTRIB_JSON = ROOT / "figures/main_v3/fig4_data.json"
ABLATION_JSON = ROOT / "results/deepis_direct/revision/channel_ablation_deviation.json"

CELLS = ("h1hesc", "gm12878", "imr90", "k562")
CELL_LABEL = {"h1hesc": "H1-hESC", "gm12878": "GM12878", "imr90": "IMR-90", "k562": "K562"}
TRACKS = ("CTCF", "RAD21")
FACTORS = (0.0, 0.5, 1.5, 2.0)
UNPERTURBED = 1.0


def _sem(a: np.ndarray, axis: int = 0) -> np.ndarray:
    return a.std(axis=axis, ddof=1) / np.sqrt(a.shape[axis])


def _write(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {path}  ({len(rows)} rows)")


def panel_a_distance() -> None:
    """Attribution decay with distance from the window centre."""
    data = json.loads(ATTRIB_JSON.read_text())["cells"]
    rows = []
    for cell in CELLS:
        prof = np.asarray(data[cell]["distance_profile_per_fold"], dtype=np.float64)
        dist = data[cell]["distance_bin_lo_kb"]
        mean = prof.mean(axis=0)
        half = 2.0 * _sem(prof)
        for d, m, h in zip(dist, mean, half):
            rows.append([CELL_LABEL[cell], int(d), round(float(m), 5),
                         round(float(m - h), 5), round(float(m + h), 5)])
    _write(FIG7 / "interp_distance_clean.csv", ["cell", "dist_kb", "imp", "lo", "hi"], rows)


def _dose_means() -> dict[tuple[str, str, float], tuple[float, float]]:
    """(cell, track, factor) -> (mean dIS, SEM) over pooled per-locus values."""
    out = {}
    for cell in CELLS:
        with np.load(FIG7 / f"interp_perlocus_{cell}.npz") as z:
            for track in TRACKS:
                for f in FACTORS:
                    a = np.asarray(z[f"dose_{track}_{f}"], dtype=np.float64)
                    out[(cell, track, f)] = (float(a.mean()), float(_sem(a)))
    return out


def panel_c_dose(dose: dict[tuple[str, str, float], tuple[float, float]]) -> None:
    """Dose-response curves, with the unperturbed reference point inserted."""
    rows = []
    for cell in CELLS:
        for track in TRACKS:
            rows.append([CELL_LABEL[cell], track, UNPERTURBED, 0.0, 0.0])
            for f in FACTORS:
                m, s = dose[(cell, track, f)]
                rows.append([CELL_LABEL[cell], track, f, round(m, 4), round(s, 4)])
    _write(FIG7 / "dose_clean_ci.csv", ["cell", "track", "factor", "dIS", "sem"], rows)


def panel_d_dissociation(dose: dict[tuple[str, str, float], tuple[float, float]]) -> None:
    """Necessity of a track vs how consistently its dose-response is graded."""
    ablation = json.loads(ABLATION_JSON.read_text())["cells"]
    rows = []
    for track in TRACKS:
        deltas = [ablation[c][f"drop_{track}"]["delta_vs_full"] for c in CELLS]
        importance = float(np.mean(np.abs(deltas)))
        graded = []
        for cell in CELLS:
            m = {f: dose[(cell, track, f)][0] for f in FACTORS}
            graded.append(abs(m[0.0]) > abs(m[0.5]) and abs(m[2.0]) > abs(m[1.5]))
        rows.append([track, round(importance, 4), round(float(np.mean(graded)), 4)])
    _write(FIG7 / "dissociation_clean.csv", ["track", "importance", "sign_consistency"], rows)


def main() -> None:
    panel_a_distance()
    dose = _dose_means()
    panel_c_dose(dose)
    panel_d_dissociation(dose)


if __name__ == "__main__":
    main()
