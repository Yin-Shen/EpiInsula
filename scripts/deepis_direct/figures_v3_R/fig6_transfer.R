#!/usr/bin/env Rscript
# =============================================================================
# Fig 6 — Cross-cell-type extension of EpiInsula (motivation → biological bound
#          → label-free recovery → label-efficient closure). All CLEAN provenance
#          (5-fold outer-CV, train_robust); diagonal reproduces frozen within-cell.
#   A  Zero-shot transfer matrix (source model × target cell); within-cell on the
#      diagonal (blue outline). Off-diagonal = apply a source model to a new cell.
#   B  A model-free biological ceiling bounds transfer: the cross-cell measured-IS
#      conservation (r≈0.74) is the best any label-free method can reach. IMR-90
#      transfer already sits at this ceiling; H1/GM/K562 leave an ADAPTABLE gap.
#   C  Zero-label AdaBN recalibration recovers the input-covariate-shift part of
#      that gap with NO target labels (largest for IMR→/K562).
#   D  Few-shot closure: 1% target labels reach 93–98% of the within-cell ceiling
#      and dominate from-scratch at every budget. The residual is task-intrinsic
#      (cell-specific biology), not a model defect.
# Story: cross-cell transfer is bounded by biology, then closed cheaply — framed
# as a task property with a remedy, not a hidden negative.
# =============================================================================
EPIINSULA_ROOT <- Sys.getenv("EPIINSULA_ROOT", unset = normalizePath("."))
suppressMessages({ library(ggplot2); library(patchwork); library(scales); library(grid); library(tidyr) })
source(file.path(EPIINSULA_ROOT, "scripts/deepis_direct/figures_v3_R/figure_theme.R"))
DATA <- file.path(EPIINSULA_ROOT, "results/deepis_direct/fig7")
rd <- function(f) read.csv(file.path(DATA, f), stringsAsFactors = FALSE, check.names = FALSE)
CONS <- 0.739                       # mean cross-cell measured-IS conservation ceiling

# ============================================================== A: matrix =====
A <- rd("panelA_matrix.csv")
A$source_lbl <- factor(A$source_lbl, levels = rev(CELL_LEVELS))
A$target_lbl <- factor(A$target_lbl, levels = CELL_LEVELS)
pA <- ggplot(A, aes(target_lbl, source_lbl, fill = pearson)) +
  geom_tile(colour = "white", linewidth = 0.8) +
  geom_tile(data = subset(A, is_diag == 1), colour = "#1F4E79", linewidth = 1.1, fill = NA) +
  geom_text(aes(label = sprintf("%.2f", pearson),
                fontface = ifelse(is_diag == 1, "bold", "plain")), size = 2.9) +
  scale_fill_gradientn(colours = c("#D1495B", "#E9A26B", "#F7F4C0", "#8FCCC2", "#2A7F76"),
                       limits = c(0.2, 0.9), oob = scales::squish, name = "Pearson r",
                       guide = guide_colourbar(barheight = unit(20, "mm"), barwidth = unit(3, "mm"))) +
  scale_x_discrete(position = "top") +
  labs(x = NULL, y = "source model") +
  theme_epi() +
  theme(panel.grid = element_blank(), axis.line = element_blank(), axis.ticks = element_blank(),
        axis.title.x = element_blank(), axis.text.x = element_text(angle = 20, hjust = 0),
        legend.title = element_text(size = 7), plot.margin = margin(17, 6, 4, 5))

# ============================================================== B: ceiling =====
CE <- rd("ceiling.csv")
CE$cf <- factor(CE$cell, levels = CELL_LEVELS)
# per-cell decomposition: transfer-in (point) → conservation ceiling (line) → within (diamond)
pB <- ggplot(CE, aes(cf)) +
  annotate("rect", xmin = 0.4, xmax = 4.6, ymin = CONS - 0.012, ymax = CONS + 0.012,
           fill = "#D1495B", alpha = 0.10) +
  geom_hline(yintercept = CONS, linetype = "22", colour = "#D1495B", linewidth = 0.5) +
  geom_segment(aes(xend = cf, y = transfer, yend = within, colour = cf),
               linewidth = 0.9, alpha = 0.5) +
  geom_point(aes(y = transfer, colour = cf), size = 2.6) +
  geom_point(aes(y = within), shape = 18, size = 3.1, colour = "#1F4E79") +
  annotate("point", x = 0.78, y = 0.40, shape = 16, size = 2.0, colour = "grey40") +
  annotate("text",  x = 0.92, y = 0.40, hjust = 0, size = 2.3, colour = "grey30", label = "zero-shot") +
  annotate("point", x = 0.78, y = 0.35, shape = 18, size = 2.4, colour = "#1F4E79") +
  annotate("text",  x = 0.92, y = 0.35, hjust = 0, size = 2.3, colour = "grey30", label = "within-cell") +
  scale_colour_manual(values = CELL_COLS, breaks = CELL_LEVELS, guide = "none") +
  scale_y_continuous(limits = c(0.28, 0.90), breaks = seq(0.3, 0.9, 0.2)) +
  labs(x = NULL, y = "pooled OOF Pearson r") +
  theme_epi() +
  theme(plot.title = element_text(margin = margin(b = 5, l = 13), size = TITLE_SIZE - 1),
        panel.grid.major.x = element_blank(), axis.text.x = element_text(angle = 20, hjust = 1),
        plot.margin = margin(5, 6, 4, 5))

# ============================================================== C: AdaBN =======
Bd <- rd("panelB_adabn.csv")
Bd$target_lbl <- factor(Bd$target_lbl, levels = CELL_LEVELS)
Bl <- pivot_longer(Bd, c(zero_shot, adabn), names_to = "stage", values_to = "r")
Bl$stage <- factor(Bl$stage, levels = c("zero_shot", "adabn"),
                   labels = c("zero-shot", "+AdaBN (0 labels)"))
pC <- ggplot(Bl, aes(target_lbl, r, fill = stage)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.66) +
  geom_hline(yintercept = CONS, linetype = "22", colour = "#D1495B", linewidth = 0.45) +
  scale_fill_manual(values = c("zero-shot" = "#C4CAD0", "+AdaBN (0 labels)" = "#33628E"), name = NULL) +
  scale_y_continuous(limits = c(0, 0.94), breaks = seq(0, 0.8, 0.2), expand = expansion(mult = c(0, 0.02))) +
  labs(x = NULL, y = "mean transfer-in Pearson r") +
  theme_epi() +
  theme(plot.title = element_text(margin = margin(b = 5, l = 13), size = TITLE_SIZE - 1),
        panel.grid.major.x = element_blank(), axis.text.x = element_text(angle = 20, hjust = 1),
        legend.position = c(0.02, 0.98), legend.justification = c(0, 1),
        legend.key.size = unit(3, "mm"), legend.text = element_text(size = 6.8),
        plot.margin = margin(5, 6, 4, 5))

# ============================================================== D: few-shot ====
CF <- file.path(DATA, "panelC_fewshot.csv")
if (!file.exists(CF))
  stop("panelC_fewshot.csv is absent. Run scripts/deepis_direct/fig6_prep_transfer_csv.py; ",
       "if it reports missing few-shot runs, the few-shot campaign has to be re-executed ",
       "(fig7_fewshot.py --execute) -- see README section 7.")
Cf <- rd("panelC_fewshot.csv")
Cf$target_lbl <- factor(Cf$target_lbl, levels = CELL_LEVELS)
xlv <- c(0, 0.5, 1, 5, 25)
Cf$xi <- match(Cf$budget_pct, xlv)
ref <- unique(Cf[, c("target_lbl", "within", "conservation")])
pD <- ggplot() +
  geom_hline(data = ref, aes(yintercept = conservation), linetype = "dotted",
             colour = "grey55", linewidth = 0.4) +
  geom_hline(data = ref, aes(yintercept = within, colour = target_lbl),
             linetype = "22", linewidth = 0.5, alpha = 0.8) +
  geom_line(data = subset(Cf, arm == "scratch"),
            aes(xi, pearson, colour = target_lbl), linewidth = 0.5, alpha = 0.45) +
  geom_point(data = subset(Cf, arm == "scratch"),
             aes(xi, pearson, colour = target_lbl), shape = 4, size = 1.4, alpha = 0.6) +
  geom_line(data = subset(Cf, arm == "finetune"),
            aes(xi, pearson, colour = target_lbl), linewidth = 0.9) +
  geom_errorbar(data = subset(Cf, arm == "finetune"),
                aes(xi, ymin = pearson - sd, ymax = pearson + sd, colour = target_lbl),
                width = 0.12, linewidth = 0.4) +
  geom_point(data = subset(Cf, arm == "finetune"),
             aes(xi, pearson, colour = target_lbl), size = 1.9) +
  facet_wrap(~ target_lbl, nrow = 1) +
  scale_colour_manual(values = CELL_COLS, breaks = CELL_LEVELS, guide = "none") +
  scale_x_continuous(breaks = seq_along(xlv), labels = c("0", "0.5", "1", "5", "25"),
                     expand = expansion(mult = 0.06)) +
  scale_y_continuous(limits = c(0.15, 0.9), breaks = seq(0.2, 0.9, 0.2)) +
  labs(x = "target-label budget (%)", y = "pooled OOF Pearson r") +
  theme_epi() +
  theme(plot.title = element_text(margin = margin(b = 4, l = 13), size = TITLE_SIZE - 1),
        panel.grid.major.x = element_blank(),
        strip.text = element_text(face = "bold", margin = margin(1, 0, 2, 0)),
        panel.spacing.x = unit(2.6, "mm"), plot.margin = margin(5, 6, 4, 5))

# ============================================================== compose ========
pA <- panel_tag(pA, "A"); pB <- panel_tag(pB, "B"); pC <- panel_tag(pC, "C"); pD <- panel_tag(pD, "D")
top <- pA + pB + pC + plot_layout(widths = c(1.05, 1.0, 0.95))
fig <- top / pD + plot_layout(heights = c(1, 0.82))
save_fig(fig, "Fig6", width_mm = 183, height_mm = 140)

cat(sprintf("diag mean %.3f | transfer-in mean %.3f | ceiling %.3f\n",
            mean(A$pearson[A$is_diag == 1]), mean(A$pearson[A$is_diag == 0]), CONS))
cat("ceiling gaps (transfer→ceiling):\n"); print(CE[, c("cell","transfer","ceiling","within","gap_below_ceiling")])
for (t in CELL_LEVELS) {
  ft1 <- Cf$pearson[Cf$target_lbl == t & Cf$arm == "finetune" & Cf$budget_pct == 1]
  wi <- unique(Cf$within[Cf$target_lbl == t])
  cat(sprintf("  1%% %-9s %.3f / %.3f = %.0f%%\n", t, ft1, wi, 100 * ft1 / wi))
}
cat("Fig6 done\n")
