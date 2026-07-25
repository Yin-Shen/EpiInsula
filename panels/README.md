# Pre-rendered browser panels

pyGenomeTracks renders embedded by Fig 5 and Fig 7. They are kept here because
regenerating them needs the Hi-C and Micro-C contact matrices (~23 GB, see
`DATA_DOWNLOAD.md`), which are not part of this repository.

| File | Figure | Rebuild with |
|---|---|---|
| `fig5_clean.png` | Fig 5A, GM12878 chr10:61.6–62.9 Mb | `figures/fig5_panelA_browser.py` |
| `fig5_bcl6.png` | Fig 5B, GM12878 BCL6 locus with Micro-C | `figures/fig5_panelB_browser.py` |
| `fig7_col3a1.png` | Fig 7A, IMR-90 versus K562 at COL3A1 | `figures/fig7_panelA_browser.py` |

All three are rendered at 600 dpi.
