#!/usr/bin/env Rscript
# =============================================================================
# Supplementary Fig S3 — Consensus-relative decomposition does not hold (G4=false).
# The stated reason the cross-cell result (Fig6) is framed as label-efficient
# transfer, NOT as an additive cell-general / cell-specific decomposition.
#   A  Incremental R^2 of the model over the cross-cell consensus baseline, per
#      cell (fold-block 95% CI): positive only for IMR-90; H1 negative, GM/K562
#      not distinguishable from 0. -> no uniform cell-specific additive gain.
#   B  Partial Pearson of prediction with the target controlling for the
#      consensus, per cell: positive and significant in ALL four cells -> the
#      model does track cell-specific deviation, but (A) shows this does not
#      exceed the consensus in additive-R^2 terms for 3/4 cells.
# Honest nuance retained, not hidden; endpoints estimand-labelled.
# =============================================================================
EPIINSULA_ROOT <- Sys.getenv("EPIINSULA_ROOT", unset = normalizePath("."))
suppressMessages({ library(ggplot2); library(patchwork); library(grid) })
source(file.path(EPIINSULA_ROOT, "scripts/deepis_direct/figures_v3_R/figure_theme.R"))
d <- read.csv(file.path(EPIINSULA_ROOT, "results/deepis_direct/supplement/g4_decomposition.csv"),
              stringsAsFactors = FALSE)
d$cf <- factor(d$cell, levels = CELL_LEVELS)

pA <- ggplot(d, aes(cf, inc_r2, colour = cf)) +
  geom_hline(yintercept = 0, linetype = "22", colour = "grey45", linewidth = 0.4) +
  geom_errorbar(aes(ymin = inc_lo, ymax = inc_hi), width = 0.18, linewidth = 0.5) +
  geom_point(size = 2.6) +
  scale_colour_manual(values = CELL_COLS, guide = "none") +
  scale_y_continuous(limits = c(-0.45, 0.5), breaks = seq(-0.4, 0.4, 0.2)) +
  annotate("text", x = 3, y = 0.47, label = "only IMR-90 > 0", size = 2.6, colour = "#4C9F70") +
  annotate("text", x = 0.55, y = -0.30, hjust = 0, size = 2.5, colour = "grey35",
           label = "G4 = false: not uniformly positive") +
  labs(x = NULL, y = "Δ R² vs consensus") +
  theme_epi() +
  theme(axis.text.x = element_text(angle = 20, hjust = 1),
        panel.grid.major.x = element_blank(), plot.margin = margin(14, 6, 4, 5))

pB <- ggplot(d, aes(cf, partial_r, colour = cf)) +
  geom_hline(yintercept = 0, linetype = "22", colour = "grey45", linewidth = 0.4) +
  geom_errorbar(aes(ymin = partial_lo, ymax = partial_hi), width = 0.18, linewidth = 0.5) +
  geom_point(size = 2.6) +
  scale_colour_manual(values = CELL_COLS, guide = "none") +
  scale_y_continuous(limits = c(0, 0.85), breaks = seq(0, 0.8, 0.2), expand = expansion(mult = c(0, 0.02))) +
  annotate("text", x = 2.5, y = 0.08, hjust = 0.5, size = 2.5, colour = "grey35",
           label = "positive & significant in all four cells") +
  labs(x = NULL, y = "partial r | consensus") +
  theme_epi() +
  theme(axis.text.x = element_text(angle = 20, hjust = 1),
        panel.grid.major.x = element_blank(), plot.margin = margin(14, 6, 4, 5))

fig <- panel_tag(pA, "A") + panel_tag(pB, "B") + plot_layout(widths = c(1, 1))
save_fig(fig, "SF1_g4_decomposition", width_mm = 183, height_mm = 74)
cat("S3 G4 decomposition: incR2", paste(sprintf("%.2f", d$inc_r2), collapse = "/"),
    "| partial_r", paste(sprintf("%.2f", d$partial_r), collapse = "/"), "\n")
