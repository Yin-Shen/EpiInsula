#!/usr/bin/env Rscript
# =============================================================================
# Supplementary Fig SF2 — Per-chromosome held-out accuracy, all 22 autosomes ×
# 4 cell lines (seedwise-mean pooled OOF Pearson). Full companion to Fig2B; shows
# the complete heterogeneity behind the headline per-cell numbers. K562 chr22
# is the single low outlier (consistent with the t(9;22) rearrangement).
# =============================================================================
EPIINSULA_ROOT <- Sys.getenv("EPIINSULA_ROOT", unset = normalizePath("."))
suppressMessages({ library(ggplot2); library(scales); library(grid) })
source(file.path(EPIINSULA_ROOT, "scripts/deepis_direct/figures_v3_R/figure_theme.R"))
d <- read.csv(file.path(EPIINSULA_ROOT, "figures/main_v3_R/fig2_data/panelB.csv"), stringsAsFactors = FALSE)
d$cf <- factor(d$cell, levels = rev(CELL_LEVELS))          # H1 top
d$chrom <- factor(d$chrom, levels = 1:22)

p <- ggplot(d, aes(chrom, cf, fill = pearson)) +
  geom_tile(colour = "white", linewidth = 0.6) +
  geom_text(aes(label = sprintf("%.2f", pearson),
                colour = round(pearson, 2) > 0.79), size = 2.0) +
  scale_fill_gradientn(colours = SEQ_COLS, limits = c(0.66, 0.92), name = "Pearson r",
                       guide = guide_colourbar(barheight = unit(4, "mm"), barwidth = unit(40, "mm"),
                                               direction = "horizontal", title.position = "left")) +
  scale_colour_manual(values = c("FALSE" = "#1A3A4A", "TRUE" = "white"), guide = "none") +
  labs(x = "chromosome", y = NULL) +
  coord_fixed(ratio = 1) +
  theme_epi() +
  theme(plot.title = element_text(margin = margin(b = 5, l = 4), size = TITLE_SIZE - 1),
        panel.grid = element_blank(), axis.line = element_blank(), axis.ticks = element_blank(),
        legend.position = "bottom", legend.title = element_text(size = 7, vjust = 1),
        plot.margin = margin(5, 6, 4, 5))
save_fig(p, "SF2_per_chromosome", width_mm = 183, height_mm = 62)
cat("SF2 per-chrom: K562 chr22 =", d$pearson[d$cell == "K562" & d$chrom == 22], "\n")
