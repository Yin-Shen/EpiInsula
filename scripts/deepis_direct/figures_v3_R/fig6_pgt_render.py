#!/usr/bin/env python
"""
Render the Fig6 panel-A pyGenomeTracks .ini via the pyGenomeTracks Python API
(instead of the CLI) so that we can control the Hi-C colorbar.

Why this exists (layout fix, no science change):
  pyGenomeTracks draws the Hi-C colorbar in grid column 0, flush against the
  figure's left margin (DEFAULT_MARGINS['left'] = 0.04), with the tick labels
  placed to the *left* of the bar. The default auto ticks for the 0-0.02
  contact-frequency range are 6-character strings (0.0175, 0.0125, ...), whose
  leading characters run past the figure's left edge (x=0) and get clipped -
  only the short "0.02" survives intact. That makes the colour scale unreadable.

  Fix (option b): keep the identical heatmap / colormap / clim (0-0.02, no data
  change) but show short, unambiguous ticks in units of 1e-2 (0.0, 0.5, 1.0,
  1.5, 2.0) with a "x10^-2" unit note, and widen the left margin a touch for
  safety. Nothing about the matrix, colormap, or value range is altered.

Run under the pgt env python:
  $PGT_PYTHON fig6_pgt_render.py <ini> <region> <out>
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

import pygenometracks.tracksClass as tracksClass
from pygenometracks.tracks.GenomeTrack import GenomeTrack

INI, REGION, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

# Widen the left figure margin so even the (now short) colorbar tick labels have
# clear room and can never be clipped at the figure edge. Default was 0.04.
tracksClass.DEFAULT_MARGINS['left'] = 0.075


def _plot_custom_cobar(self, axis, fraction=0.95):
    """Hi-C colorbar with short x10^-2 ticks and a unit note (layout only)."""
    cobar = plt.colorbar(self.last_img_plotted, ax=axis, fraction=fraction)
    cobar.solids.set_edgecolor("face")
    cobar.ax.tick_params(labelsize="smaller")
    cobar.ax.yaxis.set_ticks_position("left")

    vmin, vmax = cobar.mappable.get_clim()
    # Adaptive, readable ticks: pick a display unit (x10^exp) from vmax so labels fall
    # in ~[0,10), plus <=5 "nice" ticks. Avoids the old fixed-0.005 step, which
    # overprinted ~13 labels when vmax was large (std Hi-C) and left a lone 0.0 when
    # vmax was tiny (Micro-C balanced contacts ~1 order of magnitude smaller).
    from matplotlib.ticker import MaxNLocator
    exp = int(np.floor(np.log10(vmax))) if vmax > 0 else -2
    unit = 10.0 ** exp
    ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(0.0, vmax)
    ticks = ticks[(ticks >= -1e-12) & (ticks <= vmax + 1e-9)]
    cobar.set_ticks(ticks)
    labels = cobar.ax.set_yticklabels([f"{t / unit:.1f}" for t in ticks])
    # keep the extreme labels from spilling past the bar ends
    if labels:
        labels[0].set_verticalalignment("bottom")
        labels[-1].set_verticalalignment("top")
    # unit note directly above the bar (per-colorbar exponent)
    cobar.ax.set_title(rf"$\times10^{{{exp}}}$", fontsize="x-small", pad=3)


GenomeTrack.plot_custom_cobar = _plot_custom_cobar

from pygenometracks.plotTracks import main  # noqa: E402

main(["--tracks", INI,
      "--region", REGION,
      "--width", "24",
      "--dpi", "600",
      "--trackLabelFraction", "0.10",
      "--fontSize", "11",
      "-o", OUT])
print("[png]", OUT)
