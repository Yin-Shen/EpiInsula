#!/usr/bin/env Rscript
# =============================================================================
# Fig 4 (merged, CLEAN provenance) — Descriptive interpretability of the read-out.
# Merges old Fig4 (distance) + the Interp-DEEP composite onto clean 5-fold
# train_robust models; weaker grad*input/occlusion/transplant/window/conditional
# demoted to supplement (per figure-architecture spec 2026-07-15).
#   A  Where the model reads: attribution decay, cell-specific effective width.
#   B  What it needs: clean leave-one-track-out necessity, delta deviation-skill +-95% CI.
#   C  Dose-response: CTCF directional (monotone, sign-consistent); RAD21 large but
#      non-monotone. (mean +- s.e.m. over pooled OOF loci)
#   D  Importance vs directional consistency dissociate: RAD21 higher necessity but
#      only 0.5 sign-consistency; CTCF lower necessity, 1.0 consistency.
#   E  CTCF x RAD21 interaction is cell-specific and SUB-additive/saturating in H1
#      (joint - Sigma = +0.16: joint suppression is weaker than the sum of single-track
#      effects, since both main effects are suppressive/negative), near-zero elsewhere.
# Descriptive read-out only; forbidden-causal-verb ledger enforced in caption.
# =============================================================================
EPIINSULA_ROOT <- Sys.getenv("EPIINSULA_ROOT", unset = normalizePath("."))
suppressMessages({ library(ggplot2); library(patchwork); library(scales); library(grid) })
source(file.path(EPIINSULA_ROOT, "scripts/deepis_direct/figures_v3_R/figure_theme.R"))
F7 <- file.path(EPIINSULA_ROOT, "results/deepis_direct/fig7")
TIDY <- file.path(EPIINSULA_ROOT, "results/deepis_direct/revision/tidy")
rd <- function(p) read.csv(p, stringsAsFactors = FALSE, check.names = FALSE)
# distinct from CELL_COLS (teal/amber/green/rose) so track hues in the dose-response
# panel are never confused with the cell hues used in the per-cell panels
TRK <- c("CTCF" = "#8E44AD", "RAD21" = "#33628E", "ATAC-seq" = "#D9822B")

# ---- A: spatial decay ----
A <- rd(file.path(F7, "interp_distance_clean.csv")); A$cf <- factor(A$cell, levels = CELL_LEVELS)
pA <- ggplot(A, aes(dist_kb, imp, colour = cf, fill = cf)) +
  geom_ribbon(aes(ymin = lo, ymax = hi), colour = NA, alpha = 0.15) +
  geom_line(linewidth = 0.8) +
  scale_colour_manual(values = CELL_COLS, breaks = CELL_LEVELS, name = NULL) +
  scale_fill_manual(values = CELL_COLS, guide = "none") +
  scale_x_continuous(breaks = c(0, 200, 400, 600)) +
  labs(x = "distance from center (kb)", y = "attribution") +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE, override.aes = list(size = 1.5))) +
  theme_epi() + theme(plot.title = element_text(margin = margin(b = 3, l = 13)),
        legend.position = "top", legend.justification = "left", legend.box.spacing = unit(0.6, "mm"),
        legend.text = element_text(size = 6.5), legend.key.size = unit(3, "mm"), plot.margin = margin(4, 5, 3, 4))

# ---- B: clean necessity ----
B <- rd(file.path(TIDY, "channel_ablation_deviation.csv")); B <- B[B$condition != "full", ]
CL <- c(h1hesc = "H1-hESC", gm12878 = "GM12878", imr90 = "IMR-90", k562 = "K562")
B$cf <- factor(CL[B$cell], levels = CELL_LEVELS)
CO <- c(drop_CTCF = "CTCF", drop_RAD21 = "RAD21", drop_ATAC = "ATAC", drop_histones = "histones")
B$track <- factor(CO[B$condition], levels = rev(c("RAD21", "histones", "CTCF", "ATAC")))
pB <- ggplot(B, aes(delta_vs_full, track)) +
  geom_vline(xintercept = 0, linetype = "22", colour = "grey45", linewidth = 0.4) +
  geom_errorbarh(aes(xmin = delta_ci_lo, xmax = delta_ci_hi), height = 0, linewidth = 0.45, colour = "#6B7580") +
  geom_point(aes(colour = delta_vs_full < 0), size = 1.7) + facet_wrap(~ cf, nrow = 1) +
  scale_colour_manual(values = c("TRUE" = "#1F4E79", "FALSE" = "#D1495B"), guide = "none") +
  scale_x_continuous(breaks = c(-0.06, 0)) +
  labs(x = "Δ deviation-skill on removal", y = NULL) +
  theme_epi() + theme(plot.title = element_text(margin = margin(b = 3, l = 13), size = TITLE_SIZE - 2),
        strip.text = element_text(face = "bold", margin = margin(1, 0, 1.5, 0)),
        panel.spacing.x = unit(2, "mm"), plot.margin = margin(4, 5, 3, 4))

# ---- C: dose-response, facet by track ----
C <- rd(file.path(F7, "dose_clean_ci.csv")); C$cf <- factor(C$cell, levels = CELL_LEVELS)
C$tk <- factor(C$track, levels = c("CTCF", "RAD21"))
pC <- ggplot(C, aes(factor, dIS, colour = cf)) +
  geom_hline(yintercept = 0, linetype = "22", colour = "grey55", linewidth = 0.35) +
  geom_ribbon(aes(ymin = dIS - sem, ymax = dIS + sem, fill = cf), colour = NA, alpha = 0.18) +
  geom_line(linewidth = 0.7) + geom_point(size = 1.2) +
  facet_wrap(~ tk, nrow = 1) +
  scale_colour_manual(values = CELL_COLS, breaks = CELL_LEVELS, guide = "none") +
  scale_fill_manual(values = CELL_COLS, guide = "none") +
  scale_x_continuous(breaks = c(0, 1, 2)) +
  labs(x = "central-signal scaling factor", y = "ΔIS") +
  theme_epi() + theme(plot.title = element_text(margin = margin(b = 3, l = 13), size = TITLE_SIZE - 2),
        strip.text = element_text(face = "bold"), panel.spacing.x = unit(2, "mm"), plot.margin = margin(4, 5, 3, 4))

# ---- D: dissociation ----
D <- rd(file.path(F7, "dissociation_clean.csv")); D$tk <- factor(D$track, levels = names(TRK))
pD <- ggplot(D, aes(importance, sign_consistency, colour = tk)) +
  geom_point(size = 3.6) + geom_text(aes(label = track), vjust = -1.1, size = 2.7, show.legend = FALSE) +
  scale_colour_manual(values = TRK, guide = "none") +
  scale_y_continuous(limits = c(-0.15, 1.2), breaks = c(0, 0.5, 1)) +
  scale_x_continuous(limits = c(0.02, 0.045), expand = expansion(mult = c(0.2, 0.2))) +
  labs(x = "necessity (Δ dev-skill)", y = "sign consistency") +
  theme_epi() + theme(plot.title = element_text(margin = margin(b = 3, l = 13), size = TITLE_SIZE - 1),
        plot.margin = margin(4, 8, 3, 4))

# ---- E: CTCF x RAD21 interaction ----
E <- rd(file.path(F7, "interp_nonlin_clean.csv")); E$cf <- factor(E$cell, levels = CELL_LEVELS)
E$sem <- E$interaction_std / sqrt(5)
pE <- ggplot(E, aes(cf, interaction, fill = cf)) +
  geom_hline(yintercept = 0, colour = "grey55", linewidth = 0.35) +
  geom_col(width = 0.66) +
  geom_errorbar(aes(ymin = interaction - sem, ymax = interaction + sem), width = 0.2, linewidth = 0.4) +
  scale_fill_manual(values = CELL_COLS, guide = "none") +
  labs(x = NULL, y = "joint − Σ") +
  theme_epi() + theme(plot.title = element_text(margin = margin(b = 3, l = 13), size = TITLE_SIZE - 1),
        axis.text.x = element_text(angle = 25, hjust = 1), plot.margin = margin(4, 5, 3, 4))

pA <- panel_tag(pA, "A"); pB <- panel_tag(pB, "B"); pC <- panel_tag(pC, "C"); pD <- panel_tag(pD, "D"); pE <- panel_tag(pE, "E")
top <- pA + pB + plot_layout(widths = c(1, 1.7))
bot <- pC + pD + pE + plot_layout(widths = c(1.7, 1, 1))
fig <- top / bot + plot_layout(heights = c(1, 1))
save_fig(fig, "Fig4", width_mm = 183, height_mm = 118)
cat("CTCF necessity/sign:", D$importance[D$track=="CTCF"], D$sign_consistency[D$track=="CTCF"],
    "| RAD21:", D$importance[D$track=="RAD21"], D$sign_consistency[D$track=="RAD21"], "\n")
cat("H1 interaction:", E$interaction[E$cell=="H1-hESC"], "±", round(E$sem[E$cell=="H1-hESC"],3), "\n")
cat("Fig4 clean merged done\n")
