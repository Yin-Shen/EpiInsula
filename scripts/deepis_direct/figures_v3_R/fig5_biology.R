#!/usr/bin/env Rscript
# =============================================================================
# Fig 5 — Within-cell prediction fidelity: two-locus localization + boundary recovery.
#   A  chr10:61.6-62.9 Mb (GM12878) — faithful reconstruction: predicted IS (navy) tracks
#      measured IS (gray) across a multi-domain region; every measured-IS boundary
#      (coincident dip) recovered (7/7, window r=0.95). No boundary lines.
#   B  chr3:187.60-187.88 Mb (GM12878) — EpiInsula localizes the strong insulation boundary at
#      the BCL6 locus (B-lineage landmark: germinal-centre master TF / lymphoma oncogene) to
#      within ~1-2 bins (10-20 kb): measured IS (gray, z min -5.7) and predicted IS (navy, z min
#      -3.9) both dip at the same boundary — localization agrees, though predicted amplitude is
#      compressed (shallower). The boundary carries co-localized CTCF+RAD21 occupancy (both are
#      MODEL INPUTS, so this describes what the model reads, not independent validation).
#      Higher-resolution Micro-C (same cell type, GM12878) confirms the boundary is not a
#      low-resolution/protocol artifact. No claim of out-performing the experiment.
# Fig5 is a focused two-panel within-cell fidelity figure (browser reconstruction + locus
# localization). Quantitative accuracy (pooled Pearson, boundary F1 per method/cell) lives in
# Fig3; the aggregate CTCF/RAD21-enrichment panel and the EpiInsula boundary-F1 bar were dropped
# to avoid duplicating Fig3 (boundary F1) and the mildly circular CTCF/RAD21 panel. Fig7 is the
# cross-cell specificity figure.
# =============================================================================
EPIINSULA_ROOT <- Sys.getenv("EPIINSULA_ROOT", unset = normalizePath("."))
suppressMessages({
  library(ggplot2); library(patchwork); library(dplyr); library(scales); library(grid); library(png)
})
source(file.path(EPIINSULA_ROOT, "scripts/deepis_direct/figures_v3_R/figure_theme.R"))
F5  <- file.path(EPIINSULA_ROOT, "scripts/deepis_direct/figures_v3_R/fig5_data")
SCR <- file.path(EPIINSULA_ROOT, "scratch_fig5")
rd  <- function(p) read.csv(p, stringsAsFactors = FALSE)
grey_bg <- "#9AA3AB"; CAND_COL <- "#B0451F"

browser_panel <- function(pngfile) {
  img <- png::readPNG(pngfile)
  g <- grid::rasterGrob(img, width = unit(1, "npc"), height = unit(1, "npc"), interpolate = TRUE)
  ggplot() + annotation_custom(g, 0, 1, 0, 1) +
    scale_x_continuous(limits = c(0, 1), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0, 1), expand = c(0, 0)) +
    theme_void(base_size = BASE_SIZE) + theme(plot.margin = margin(2, 2, 1, 2))
}
pA <- browser_panel(file.path(SCR, "fig5_clean.png"))
pB <- browser_panel(file.path(SCR, "fig5_bcl6.png"))

# ---- shared key strip (measured / predicted / other methods / boundary) ----
pKey <- ggplot(data.frame(x = 1)) +
  annotate("rect", xmin = 0.055, xmax = 0.080, ymin = 0.30, ymax = 0.70, fill = MEASURED_COL, alpha = 0.45, colour = NA) +
  annotate("text", x = 0.087, y = 0.5, hjust = 0, size = (BASE_SIZE - 1)/.pt, colour = "#2B2B2B", label = "Measured insulation") +
  annotate("segment", x = 0.290, xend = 0.325, y = 0.5, yend = 0.5, colour = PREDICTED_COL, linewidth = 1.3) +
  annotate("text", x = 0.332, y = 0.5, hjust = 0, size = (BASE_SIZE - 1)/.pt, colour = "#2B2B2B", label = "EpiInsula predicted") +
  scale_x_continuous(limits = c(0, 1), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 1), expand = c(0, 0)) +
  theme_void() + theme(plot.margin = margin(0, 2, 2, 6))

# ---- compose (2 panels: A recon browser, B BCL6 localization+Micro-C) ----
pA <- panel_tag(pA, "A"); pB <- panel_tag(pB, "B")
fig <- pA / pB / pKey + plot_layout(heights = c(1.0, 1.06, 0.06))
save_fig(fig, "Fig5", width_mm = 183, height_mm = 150)
cat("Fig5 done | A chr10 recon 7/7 r0.95 | B BCL6 chr3:187.72-74 localize+Micro-C | (2-panel, F1 in Fig3)\n")
