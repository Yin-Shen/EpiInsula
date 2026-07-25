#!/usr/bin/env Rscript
# =============================================================================
# Fig 2 — Reproducible, calibrated within-cell prediction (clean full-autosome OOF).
# Tightened + enriched per figure-architecture spec 2026-07-15: no bare accuracy
# bar (that is Fig3's job), the ensemble demoted to a SECONDARY hollow
# marker, browser relocated to Fig5. Every locus is scored by a model that never
# trained on its chromosome (5 balanced outer folds, seeds 42/13/99).
#   A  per-cell reproducibility: 3 seeds (points) + seedwise-mean (bar); ensemble
#      hollow secondary. Seed spread is tiny.
#   B  per-chromosome seedwise-mean Pearson, all 22 autosomes, one line per cell.
#   C  predicted-vs-measured insulation density for ALL FOUR cell lines
#      (identity line + calibration slope + Pearson); the model is well-calibrated
#      in every system, not only H1.
# Primary estimand = seedwise mean everywhere (matches the Fig6 transfer diagonal).
# =============================================================================
EPIINSULA_ROOT <- Sys.getenv("EPIINSULA_ROOT", unset = normalizePath("."))
suppressMessages({ library(ggplot2); library(patchwork); library(scales); library(grid); library(jsonlite) })
source(file.path(EPIINSULA_ROOT, "scripts/deepis_direct/figures_v3_R/figure_theme.R"))
DATA <- file.path(EPIINSULA_ROOT, "figures/main_v3_R/fig2_data")
rd   <- function(f) read.csv(file.path(DATA, f), stringsAsFactors = FALSE)

# ------------------------------------------------------------------ Panel A ---
a <- rd("panelA.csv"); a$cell <- factor(a$cell, levels = CELL_LEVELS)
seeds <- a[a$kind == "seed", ]; ens <- a[a$kind == "ensemble", ]
mean_df <- aggregate(pearson ~ cell, seeds, mean)
sd_max  <- max(aggregate(pearson ~ cell, seeds, sd)$pearson)
pA <- ggplot() +
  geom_col(data = mean_df, aes(cell, pearson, fill = cell), width = 0.62, alpha = 0.30) +
  geom_errorbar(data = mean_df, aes(cell, ymin = pearson, ymax = pearson, colour = cell),
                width = 0.62, linewidth = 0.9) +
  geom_point(data = seeds, aes(cell, pearson, colour = cell, shape = "per seed"),
             size = 1.4, alpha = 0.9) +
  geom_point(data = ens, aes(cell, pearson, colour = cell, shape = "ensemble"),
             size = 2.4, stroke = 0.9, fill = NA) +
  scale_fill_manual(values = CELL_COLS, guide = "none") +
  scale_colour_manual(values = CELL_COLS, guide = "none") +
  scale_shape_manual(values = c("per seed" = 16, "ensemble" = 5), name = NULL,
                     breaks = c("per seed", "ensemble")) +
  guides(shape = guide_legend(override.aes = list(colour = "grey25", size = 1.9))) +
  coord_cartesian(ylim = c(0.70, 0.885)) +
  scale_y_continuous(breaks = seq(0.70, 0.88, 0.04)) +
  labs(x = NULL, y = "held-out Pearson r") +
  theme_epi() +
  theme(plot.title = element_text(margin = margin(b = 4, l = 14)),
        axis.text.x = element_text(size = BASE_SIZE - 1, angle = 20, hjust = 1),
        legend.position = c(0.02, 0.99), legend.justification = c(0, 1),
        legend.key.height = unit(3.2, "mm"), legend.spacing.y = unit(0.4, "mm"),
        legend.background = element_rect(fill = alpha("white", 0.65), colour = NA),
        panel.grid.major.x = element_blank(), plot.margin = margin(5, 6, 3, 5))

# ------------------------------------------------------------------ Panel B ---
b <- rd("panelB.csv"); b$cell <- factor(b$cell, levels = CELL_LEVELS)
pB <- ggplot(b, aes(chrom, pearson, colour = cell)) +
  geom_line(linewidth = 0.6) + geom_point(size = 0.95) +
  scale_colour_manual(values = CELL_COLS, breaks = CELL_LEVELS, name = NULL) +
  scale_x_continuous(breaks = c(1, 5, 10, 15, 22), expand = expansion(mult = 0.02)) +
  scale_y_continuous(limits = c(0.65, 0.925), breaks = seq(0.65, 0.90, 0.05)) +
  labs(x = "chromosome", y = "seedwise-mean Pearson r") +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE, override.aes = list(linewidth = 0.9, size = 1.3))) +
  theme_epi() +
  theme(plot.title = element_text(margin = margin(b = 4, l = 14)),
        legend.position = c(0.015, 0.02), legend.justification = c(0, 0),
        legend.key.width = unit(4.5, "mm"), legend.key.height = unit(3, "mm"),
        legend.spacing.x = unit(1, "mm"), legend.spacing.y = unit(0.3, "mm"),
        legend.background = element_rect(fill = alpha("white", 0.65), colour = NA),
        plot.margin = margin(5, 6, 3, 5))

# ------------------------------------------------------------------ Panel C ---
# predicted vs measured density for ALL four cell lines
cc <- rd("panelC_all.csv"); cc$cf <- factor(cc$cell, levels = CELL_LEVELS)
lim <- c(-2.6, 1.7)
# r/slope annotated = 3-seed (seedwise) MEAN from the stats JSON (primary estimand,
# identical to Fig3/Fig6); the density cloud is a representative single seed.
cstats <- jsonlite::fromJSON(file.path(DATA, "panelC_all_stats.json"))
stat <- do.call(rbind, lapply(CELL_LEVELS, function(cl) {
  data.frame(cf = factor(cl, levels = CELL_LEVELS),
             lab = sprintf("r = %.3f\nslope = %.2f", cstats[[cl]]$pearson, cstats[[cl]]$slope))
}))
pC <- ggplot(cc, aes(pred, meas)) +
  geom_hex(bins = 60) +
  geom_abline(slope = 1, intercept = 0, linetype = "22", colour = "grey25", linewidth = 0.35) +
  geom_text(data = stat, aes(x = lim[1] + 0.08, y = lim[2] - 0.05, label = lab),
            hjust = 0, vjust = 1, size = 2.2, colour = "#2B2B2B", lineheight = 0.95,
            inherit.aes = FALSE) +
  facet_wrap(~ cf, nrow = 1) +
  scale_fill_gradientn(colours = SEQ_COLS, trans = "log10", name = "bin count",
                       labels = trans_format("log10", math_format(10^.x)),
                       guide = guide_colourbar(barwidth = unit(2.4, "mm"), barheight = unit(14, "mm"))) +
  coord_fixed(ratio = 1, xlim = lim, ylim = lim, expand = FALSE) +
  scale_x_continuous(breaks = c(-2, 0)) + scale_y_continuous(breaks = c(-2, 0)) +
  labs(x = "predicted insulation score (z)", y = "measured IS (z)") +
  theme_epi() +
  theme(plot.title = element_text(margin = margin(b = 4, l = 14), size = TITLE_SIZE - 1),
        strip.text = element_text(face = "bold", margin = margin(1, 0, 2, 0)),
        panel.spacing.x = unit(2.2, "mm"), legend.title = element_text(size = 7),
        plot.margin = margin(5, 6, 4, 5))

# ------------------------------------------------------------------ compose ---
pA <- panel_tag(pA, "A"); pB <- panel_tag(pB, "B"); pC <- panel_tag(pC, "C")
top <- pA + pB + plot_layout(widths = c(0.82, 1.4))
fig <- top / pC + plot_layout(heights = c(1, 1.06))
save_fig(fig, "Fig2", width_mm = 183, height_mm = 120)
cat(sprintf("Fig2 done | seedwise means: %s | ensemble demoted | per-cell calibration:\n",
            paste(sprintf("%.3f", mean_df$pearson), collapse = "/")))
print(stat$lab)
