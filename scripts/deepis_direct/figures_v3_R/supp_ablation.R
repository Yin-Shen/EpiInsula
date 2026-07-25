#!/usr/bin/env Rscript
# =============================================================================
# Supplementary Fig S5 — Input leave-one-track-out on the RAW-IS target
# (estimand-robustness companion to Fig4B, which uses the consensus-relative
# deviation target). Per cell, ΔPearson when each track group is removed and the
# model retrained (mean ± seed s.d., 3 seeds). Auditable alongside the deviation
# endpoint: the two estimands agree on the qualitative ordering (RAD21 most
# necessary in H1; histones/CTCF matter in IMR/GM/K562) at different magnitudes.
# Descriptive necessity only (no causal claim).
# =============================================================================
EPIINSULA_ROOT <- Sys.getenv("EPIINSULA_ROOT", unset = normalizePath("."))
suppressMessages({ library(ggplot2); library(grid) })
source(file.path(EPIINSULA_ROOT, "scripts/deepis_direct/figures_v3_R/figure_theme.R"))
d <- read.csv(file.path(EPIINSULA_ROOT, "results/deepis_direct/revision/tidy/ablation.csv"),
              stringsAsFactors = FALSE)
d$cf <- factor(d$cell, levels = CELL_LEVELS)
d$track <- factor(sub("drop ", "", d$drop), levels = rev(c("RAD21", "histones", "CTCF", "ATAC")))
d$sem <- d$std / sqrt(d$n_seeds)

p <- ggplot(d, aes(delta, track)) +
  geom_vline(xintercept = 0, linetype = "22", colour = "grey45", linewidth = 0.4) +
  geom_errorbarh(aes(xmin = delta - sem, xmax = delta + sem), height = 0,
                 linewidth = 0.45, colour = "#6B7580") +
  geom_point(aes(colour = delta < 0), size = 1.8) +
  facet_wrap(~ cf, nrow = 1) +
  scale_colour_manual(values = c("TRUE" = "#1F4E79", "FALSE" = "#D1495B"), guide = "none") +
  scale_x_continuous(breaks = c(-0.06, -0.03, 0)) +
  labs(x = "Δ held-out Pearson on track removal", y = NULL) +
  theme_epi() +
  theme(plot.title = element_text(margin = margin(b = 4, l = 4), size = TITLE_SIZE - 1.5),
        strip.text = element_text(face = "bold", margin = margin(1, 0, 2, 0)),
        panel.spacing.x = unit(2.4, "mm"), plot.margin = margin(5, 6, 4, 5))
save_fig(p, "SF3_ablation_rawIS", width_mm = 183, height_mm = 56)
cat("S5 raw-IS LOTO: H1 drop RAD21 =",
    round(d$delta[d$cell == "H1-hESC" & d$drop == "drop RAD21"], 3),
    "| K562 drop CTCF =", round(d$delta[d$cell == "K562" & d$drop == "drop CTCF"], 3), "\n")
