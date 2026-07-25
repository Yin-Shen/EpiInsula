# =============================================================================
# EpiInsula/DeepIS — shared figure theme (ALL main figures source this)
# One place for palette, cell/method naming, typography, panel tags, saving.
# Goal: sophisticated + fresh, colour-blind-considerate, unified across figures.
# =============================================================================
EPIINSULA_ROOT <- Sys.getenv("EPIINSULA_ROOT", unset = normalizePath("."))
suppressMessages({
  library(ggplot2)
  library(patchwork)
  library(scales)
  library(grid)
})

# ---- Canonical names (use everywhere; never vary) --------------------------
CELL_LEVELS <- c("H1-hESC", "GM12878", "IMR-90", "K562")
# map internal ids -> display names
CELL_DISPLAY <- c(h1hesc = "H1-hESC", gm12878 = "GM12878",
                  imr90 = "IMR-90", k562 = "K562")

TRACK_LEVELS <- c("ATAC-seq", "CTCF", "H3K4me1", "H3K4me3", "H3K27ac", "RAD21")

# Method display names (unified across all figures/captions)
# Our model is EpiInsula (brand chosen 2026-07; DeepIS collides with Xia et al. WSDM 2021).
# The real comparison set (Fig3): EpiInsula + 3 published TAD callers + 4 baselines.
METHOD_LEVELS <- c("EpiInsula", "CT-TADB", "preciseTAD", "pTADS",
                   "MLP", "SimpleCNN", "XGBoost", "Ridge")

# ---- Palette: sophisticated + fresh, colour-blind-considerate --------------
# Cell lines: clean teal / amber / green / rose
CELL_COLS <- c(
  "H1-hESC" = "#2E86AB",   # fresh teal-blue
  "GM12878" = "#E1A730",   # warm amber
  "IMR-90"  = "#4C9F70",   # fresh green
  "K562"    = "#D1495B"    # clean rose
)

# Methods: DeepIS is the hero (deep blue); controls muted greys; published
# methods a restrained qualitative set. All desaturated for a clean look.
METHOD_COLS <- c(
  "EpiInsula"  = "#1F4E79",  # hero deep blue (our model)
  "CT-TADB"    = "#D1495B",  # rose
  "preciseTAD" = "#C77CA3",  # mauve
  "pTADS"      = "#B08A4F",  # olive
  "MLP"        = "#7A6FAD",  # muted violet
  "SimpleCNN"  = "#4C9F70",  # green
  "XGBoost"    = "#6B7580",  # dark grey
  "Ridge"      = "#95A0AB"   # mid grey
)

# Sequential (density / heatmap) — fresh blue-green ramp
SEQ_COLS <- c("#F7FBFC", "#CDE7E3", "#8FCCC2", "#4FA69B", "#2A7F76", "#134E48")
# Track colours for genome tracks (used by pyGenomeTracks ini too; keep in sync)
TRACK_COLS <- c(
  "ATAC-seq" = "#2E86AB", "CTCF" = "#D1495B", "H3K4me1" = "#4C9F70",
  "H3K4me3"  = "#E1A730", "H3K27ac" = "#7A6FAD", "RAD21" = "#33628E"
)
MEASURED_COL  <- "#4A4A4A"   # measured IS track (neutral dark grey)
PREDICTED_COL <- "#1F4E79"   # predicted IS track (hero blue)

# ---- Typography ------------------------------------------------------------
BASE_SIZE  <- 8      # journal body size (pt) at final print scale
TITLE_SIZE <- 9
TAG_SIZE   <- 11
BASE_FAMILY <- "sans"

# ---- Unified theme ---------------------------------------------------------
theme_epi <- function(base_size = BASE_SIZE, base_family = BASE_FAMILY) {
  theme_minimal(base_size = base_size, base_family = base_family) +
    theme(
      plot.title      = element_text(size = TITLE_SIZE, face = "plain",
                                     hjust = 0, margin = margin(b = 4)),
      plot.title.position = "plot",
      axis.title      = element_text(size = base_size),
      axis.text       = element_text(size = base_size - 0.5, colour = "#2B2B2B"),
      axis.line       = element_line(linewidth = 0.35, colour = "#2B2B2B"),
      axis.ticks      = element_line(linewidth = 0.3, colour = "#2B2B2B"),
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(linewidth = 0.25, colour = "#ECECEC"),
      plot.background  = element_rect(fill = "white", colour = NA),
      panel.background = element_rect(fill = "white", colour = NA),
      legend.title    = element_text(size = base_size),
      legend.text     = element_text(size = base_size - 0.5),
      legend.key.size = unit(3.4, "mm"),
      legend.background = element_blank(),
      legend.margin   = margin(1, 1, 1, 1),
      plot.margin     = margin(5, 6, 4, 5),
      strip.text      = element_text(size = base_size, face = "plain")
    )
}

# Panel tag (A/B/C/D) — consistent bold upper-left, no overlap with content
panel_tag <- function(p, tag) {
  p + labs(tag = tag) +
    theme(plot.tag = element_text(size = TAG_SIZE, face = "bold"),
          plot.tag.position = c(0.005, 0.995))
}

# Scales
scale_cell <- function(aes = "colour")
  do.call(paste0("scale_", aes, "_manual"),
          list(values = CELL_COLS, breaks = CELL_LEVELS, name = NULL))
scale_method <- function(aes = "fill")
  do.call(paste0("scale_", aes, "_manual"),
          list(values = METHOD_COLS, breaks = METHOD_LEVELS, name = NULL))

# ---- Saving: PDF (vector, cairo) + PNG (600 dpi, ragg) ----------------------
# Nature widths: single 89 mm, 1.5-col 120 mm, double 183 mm.
MM <- function(x) x  # ggsave uses mm units directly
save_fig <- function(plot, name, width_mm, height_mm,
                     outdir = file.path(EPIINSULA_ROOT, "figures/main_v3_R")) {
  dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
  pdf_path <- file.path(outdir, paste0(name, ".pdf"))
  png_path <- file.path(outdir, paste0(name, ".png"))
  ggsave(pdf_path, plot, width = width_mm, height = height_mm, units = "mm",
         device = cairo_pdf, bg = "white")
  ok_ragg <- requireNamespace("ragg", quietly = TRUE)
  ggsave(png_path, plot, width = width_mm, height = height_mm, units = "mm",
         dpi = 600, device = if (ok_ragg) ragg::agg_png else "png", bg = "white")
  message(sprintf("[saved] %s (+ .pdf)  %.0fx%.0f mm", png_path, width_mm, height_mm))
  invisible(c(pdf = pdf_path, png = png_path))
}

# Helper: order a cell factor consistently
as_cell <- function(x) factor(unname(ifelse(x %in% names(CELL_DISPLAY),
                                            CELL_DISPLAY[x], x)), levels = CELL_LEVELS)
