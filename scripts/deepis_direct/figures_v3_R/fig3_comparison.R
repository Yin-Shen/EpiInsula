#!/usr/bin/env Rscript
# =============================================================================
# Fig 3 — EpiInsula vs seven same-input controls (clean full-autosome OOF).
#   A  IS-regression accuracy: pooled OOF Pearson, 8 methods x 4 cell lines,
#      rows grouped into  Ours | Published methods | Baselines.
#   B  TAD-boundary reproduction F1: boundaries called from the MEASURED insulation
#      score are reproduced by each method's predicted-IS boundaries (identical
#      caller, matched +/-10 kb / one bin), same grouping.
#   C  Paired significance: EpiInsula - method Delta-Pearson on shared loci with
#      gap-aware block-bootstrap 95% CI + BH-FDR stars, per cell.
# Panel A/C pooled Pearson = per-seed pooled OOF Pearson, seedwise MEAN over seeds
# {42,13,99} (identical estimand to Fig2/Fig6, NOT the 3-seed prediction ensemble);
# panel B boundaries are called on the 3-seed prediction-average; Ridge deterministic.
# The three published methods (CT-TADB, preciseTAD, pTADS) are same-input
# architecture re-implementations (6 tracks, +/-700 kb, identical folds), NOT
# faithful re-runs of the original papers.
# Numbers: results/deepis_direct/fig3/{panelA,panelB,panelC}*.csv
#          (fig3_comparison_data.py; cross-checked vs the frozen baseline JSON).
# =============================================================================
EPIINSULA_ROOT <- Sys.getenv("EPIINSULA_ROOT", unset = normalizePath("."))
suppressMessages({ library(ggplot2); library(patchwork); library(scales); library(grid) })
source(file.path(EPIINSULA_ROOT, "scripts/deepis_direct/figures_v3_R/figure_theme.R"))

DATA <- file.path(EPIINSULA_ROOT, "results/deepis_direct/fig3")
rd <- function(f) read.csv(file.path(DATA, f), stringsAsFactors = FALSE, check.names = FALSE)

# ---- grouping: Ours | Published methods | Baselines ------------------------
GRP_DISP <- c(ours = "Ours", published = "Published methods", baseline = "Baselines")
GRP_LEVELS <- c("Ours", "Published methods", "Baselines")
grp_f <- function(g) factor(GRP_DISP[g], levels = GRP_LEVELS)

# ---- shared method order (best -> worst by mean pooled Pearson) -------------
A <- rd("panelA_pearson.csv")
ord <- aggregate(pooled_pearson ~ method, A, mean)
ord <- ord[order(-ord$pooled_pearson), ]
METHOD_ORD <- ord$method                       # top -> bottom (EpiInsula first)
mk_method <- function(x) factor(x, levels = rev(METHOD_ORD))   # rev -> best on top
cell_f    <- function(x) factor(x, levels = CELL_LEVELS)
is_epi    <- function(x) ifelse(x == "EpiInsula", "bold", "plain")

# facet strip: hero-blue tint for the "Ours" strip, neutral for the rest
strip_theme <- theme(
  strip.text.y = element_text(angle = 0, hjust = 0, face = "bold", size = BASE_SIZE - 0.5),
  strip.background = element_rect(fill = "#EEF2F7", colour = NA),
  panel.spacing.y = unit(1.6, "mm"))

# ============================================================== Panel A ========
A$mf <- mk_method(A$method); A$cf <- cell_f(A$cell_display); A$gf <- grp_f(A$group)
segA <- do.call(rbind, lapply(split(A, A$method), function(d)
  data.frame(method = d$method[1], group = d$group[1],
             lo = min(d$pooled_pearson), hi = max(d$pooled_pearson))))
segA$mf <- mk_method(segA$method); segA$gf <- grp_f(segA$group)

pA <- ggplot(A, aes(pooled_pearson, mf)) +
  geom_segment(data = segA, aes(x = lo, xend = hi, y = mf, yend = mf),
               inherit.aes = FALSE, colour = "grey72", linewidth = 0.7) +
  geom_point(aes(colour = cf), size = 1.9, alpha = 0.95) +
  facet_grid(gf ~ ., scales = "free_y", space = "free_y") +
  scale_colour_manual(values = CELL_COLS, breaks = CELL_LEVELS, name = NULL) +
  scale_x_continuous(limits = c(0.45, 0.9), breaks = seq(0.5, 0.9, 0.1),
                     expand = expansion(mult = c(0.01, 0.03))) +
  labs(x = "Pooled Pearson r", y = NULL) +
  guides(colour = guide_legend(nrow = 1, override.aes = list(size = 2.1))) +
  theme_epi() + strip_theme +
  theme(plot.title = element_text(margin = margin(b = 3, l = 16)),
        panel.grid.major.y = element_line(linewidth = 0.25, colour = "#EDEDED"),
        panel.grid.major.x = element_line(linewidth = 0.25, colour = "#F2F2F2"),
        legend.position = "top", legend.justification = "left",
        legend.margin = margin(0, 0, 0, 0), legend.box.spacing = unit(1, "mm"),
        plot.margin = margin(5, 6, 4, 5))

# ============================================================== Panel B ========
B <- rd("panelB_boundary.csv")
B$mf <- mk_method(B$method); B$cf <- cell_f(B$cell_display)
B$gf <- grp_f(A$group[match(B$method, A$method)])
segB <- do.call(rbind, lapply(split(B, B$method), function(d)
  data.frame(method = d$method[1], lo = min(d$f1), hi = max(d$f1))))
segB$mf <- mk_method(segB$method)
segB$gf <- grp_f(A$group[match(segB$method, A$method)])

pB <- ggplot(B, aes(f1, mf)) +
  geom_segment(data = segB, aes(x = lo, xend = hi, y = mf, yend = mf),
               inherit.aes = FALSE, colour = "grey72", linewidth = 0.7) +
  geom_point(aes(colour = cf), size = 1.9, alpha = 0.95) +
  facet_grid(gf ~ ., scales = "free_y", space = "free_y") +
  scale_colour_manual(values = CELL_COLS, breaks = CELL_LEVELS, guide = "none") +
  scale_x_continuous(limits = c(0, 0.70), breaks = seq(0, 0.6, 0.2),
                     expand = expansion(mult = c(0.01, 0.03))) +
  labs(x = "Boundary F1  (±10 kb)", y = NULL) +
  theme_epi() + strip_theme +
  theme(plot.title = element_text(margin = margin(b = 3, l = 16)),
        panel.grid.major.y = element_line(linewidth = 0.25, colour = "#EDEDED"),
        panel.grid.major.x = element_line(linewidth = 0.25, colour = "#F2F2F2"),
        axis.text.y = element_blank(), axis.ticks.y = element_blank(),
        strip.text.y = element_blank(),
        plot.margin = margin(5, 6, 4, 3))

# ============================================================== Panel C ========
C <- rd("panelC_delta.csv")
C$mf <- mk_method(C$method); C$cf <- cell_f(C$cell_display); C$gf <- grp_f(C$group)

pC <- ggplot(C, aes(delta_pearson, mf, colour = cf)) +
  geom_vline(xintercept = 0, linetype = "22", colour = "grey45", linewidth = 0.4) +
  geom_errorbarh(aes(xmin = ci_low, xmax = ci_high), height = 0, linewidth = 0.55, alpha = 0.9) +
  geom_point(size = 1.5) +
  geom_text(aes(x = ci_high, label = significance), hjust = -0.25, vjust = 0.78,
            size = 2.5, colour = "grey25") +
  facet_grid(gf ~ cf, scales = "free_y", space = "free_y") +
  scale_colour_manual(values = CELL_COLS, breaks = CELL_LEVELS, guide = "none") +
  scale_x_continuous(breaks = c(0, 0.15, 0.3), limits = c(0, 0.36),
                     expand = expansion(mult = c(0.02, 0.14))) +
  labs(x = "EpiInsula − method  (Δ pooled Pearson r)", y = NULL) +
  theme_epi() + strip_theme +
  theme(plot.title = element_text(margin = margin(b = 3, l = 16)),
        panel.grid.major.y = element_line(linewidth = 0.25, colour = "#EDEDED"),
        strip.text.x = element_text(face = "plain", margin = margin(1, 0, 1.5, 0)),
        panel.spacing.x = unit(2.4, "mm"),
        plot.margin = margin(5, 6, 4, 5))

# ============================================================== compose ========
pA <- panel_tag(pA, "A"); pB <- panel_tag(pB, "B"); pC <- panel_tag(pC, "C")
top <- pA + pB + plot_layout(widths = c(1.32, 1))
fig <- top / pC + plot_layout(heights = c(1, 1.05))

save_fig(fig, "Fig3", width_mm = 183, height_mm = 168)

# ---- console summary ----
cat("\nMethod order (top->bottom):", paste(METHOD_ORD, collapse = " > "), "\n")
cat(sprintf("Panel A EpiInsula pooled r (3-seed mean): %s\n",
            paste(sprintf("%s=%.3f", A$cell_display[A$method == "EpiInsula"],
                          A$pooled_pearson[A$method == "EpiInsula"]), collapse = "  ")))
cat(sprintf("Panel C pairs with CI excluding 0 (significant): %d / %d\n",
            sum(C$excludes_zero == "True" | C$excludes_zero == TRUE), nrow(C)))
cat("Groups: Ours(1) | Published(3: CT-TADB, preciseTAD, pTADS) | Baselines(4: MLP, SimpleCNN, XGBoost, Ridge)\n")
cat("Fig3 done\n")
