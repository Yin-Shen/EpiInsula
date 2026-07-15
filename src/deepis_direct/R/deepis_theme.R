# Shared theme / palette / IO for the EpiInsula R (ggplot2) figure pipeline.
# Q1-journal look: clean minimal, colorblind-safe (Okabe-Ito), consistent
# per-entity colors, vector (cairo_pdf) + 600 dpi PNG export, patchwork panel tags.
# Depends only on packages verified present: ggplot2, patchwork, cowplot, scales,
# ggrepel, dplyr, tidyr, grid, gtable. (ggtext/ragg/svglite/ComplexHeatmap absent.)

suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(scales)
  library(dplyr); library(tidyr); library(grid); library(ggrepel)
})

TIDY <- "/home/coder/DeepIS_v8/results/deepis_direct/revision/tidy"
FIGDIR <- "/home/coder/DeepIS_v8/figures/final"
dir.create(FIGDIR, showWarnings = FALSE, recursive = TRUE)

# Okabe-Ito colorblind-safe palette
OI <- c(black="#000000", orange="#E69F00", skyblue="#56B4E9", green="#009E73",
        yellow="#F0E442", blue="#0072B2", vermillion="#D55E00", purple="#CC79A7",
        grey="#999999")

# Fixed color per model/predictor across ALL figures (consistency = Q1 signal)
ENTITY_COL <- c(
  "EpiInsula"   = unname(OI["blue"]),
  "CNN (reference)" = unname(OI["blue"]),
  "Transformer"     = unname(OI["orange"]),
  "Hybrid"          = unname(OI["green"]),
  "Bi-LSTM"         = unname(OI["purple"]),
  "Bi-GRU"          = unname(OI["vermillion"]),
  "TCN"             = unname(OI["skyblue"]),
  "MLP"             = unname(OI["yellow"]),
  "xgboost_6track"  = unname(OI["vermillion"]),
  "ridge_6track"    = unname(OI["orange"]),
  "ridge_ctcf"      = unname(OI["skyblue"]),
  "persistence"     = unname(OI["grey"]),
  "mean"            = "#CCCCCC"
)
PRETTY <- c(xgboost_6track="XGBoost", ridge_6track="Ridge (6-track)",
            ridge_ctcf="Ridge (CTCF)", persistence="Persistence (diagnostic)",
            mean="Mean", "EpiInsula"="EpiInsula")

CELL_LEVELS <- c("H1-hESC", "GM12878", "IMR-90", "K562")
cell_factor <- function(x) factor(x, levels = CELL_LEVELS)

theme_deepis <- function(base_size = 8, base_family = "sans") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line   = element_line(linewidth = 0.35, colour = "grey20"),
      axis.ticks  = element_line(linewidth = 0.35, colour = "grey20"),
      axis.text   = element_text(colour = "grey20", size = base_size - 1),
      axis.title  = element_text(colour = "black", size = base_size),
      plot.title  = element_text(size = base_size + 1, face = "bold", hjust = 0),
      plot.subtitle = element_text(size = base_size - 1, colour = "grey35"),
      legend.title = element_text(size = base_size - 1),
      legend.text  = element_text(size = base_size - 1),
      legend.key.size = unit(3.2, "mm"),
      legend.background = element_blank(),
      strip.background = element_blank(),
      strip.text  = element_text(size = base_size, face = "bold"),
      panel.grid.major.y = element_line(linewidth = 0.25, colour = "grey92"),
      panel.grid.minor = element_blank(),
      plot.margin = margin(4, 6, 4, 4)
    )
}

# patchwork panel-letter styling (lowercase bold a,b,c ...)
tag_theme <- function(p) p & theme(plot.tag = element_text(size = 10, face = "bold"))

mm2in <- function(mm) mm / 25.4

# Save a plot as BOTH vector pdf (cairo) and 600-dpi png. w/h in mm.
save_fig <- function(plot, name, w_mm, h_mm) {
  pdf_f <- file.path(FIGDIR, paste0(name, ".pdf"))
  png_f <- file.path(FIGDIR, paste0(name, ".png"))
  ggsave(pdf_f, plot, width = mm2in(w_mm), height = mm2in(h_mm), device = cairo_pdf)
  ggsave(png_f, plot, width = mm2in(w_mm), height = mm2in(h_mm), dpi = 600,
         device = "png", type = "cairo")
  cat(sprintf("[fig] %s  (%.0fx%.0f mm)\n", name, w_mm, h_mm))
  invisible(c(pdf_f, png_f))
}

read_tidy <- function(f) read.csv(file.path(TIDY, f), stringsAsFactors = FALSE, check.names = FALSE)
