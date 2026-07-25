# =============================================================================
# ST1 — EpiInsula model architecture & hyperparameters (supplementary table)
# Rendered as a clean, unified-theme table (gt unavailable -> ggplot/grid).
# All values verified against src/deepis_direct/{model,train,data}.py and the
# recorded canonical run config (CLEAN_OOF_*/summary.json -> run_provenance).
# Output: figures/main_v3_R/ST1_model_architecture.{pdf,png} + .tsv
# =============================================================================
EPIINSULA_ROOT <- Sys.getenv("EPIINSULA_ROOT", unset = normalizePath("."))
suppressMessages({
  library(ggplot2); library(grid)
})
source(file.path(EPIINSULA_ROOT, "scripts/deepis_direct/figures_v3_R/figure_theme.R"))

OUTDIR <- file.path(EPIINSULA_ROOT, "figures/main_v3_R")
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)

# ---- Table content ---------------------------------------------------------
# Each entry: type in {colhead, section, data}; c1/c2/c3 columns.
row <- function(type, c1 = "", c2 = "", c3 = "")
  data.frame(type = type, c1 = c1, c2 = c2, c3 = c3, stringsAsFactors = FALSE)

tbl <- do.call(rbind, list(
  row("colhead", "Component", "Setting", "Notes"),

  # ---- A. Architecture -----------------------------------------------------
  row("section", "A. Model architecture — EpiInsula"),
  row("data", "Model family", "1D dilated residual CNN",
      "Basenji / Akita-style; within-cell IS regression"),
  row("data", "Input channels", "6 epigenomic tracks",
      "ATAC-seq, CTCF, H3K4me1, H3K4me3, H3K27ac, RAD21"),
  row("data", "Stem", "Conv1d k=7, width 128",
      "+ BatchNorm1d + GELU"),
  row("data", "Residual blocks", "8 dilated blocks",
      "dilations 1, 2, 4, 8, 16, 32, 64, 128"),
  row("data", "Block design", "BN-Conv(k3,dil)-GELU-1x1Conv-Drop",
      "residual add; padding = dilation (length-preserving)"),
  row("data", "Channel width", "128", ""),
  row("data", "Kernel sizes", "stem 7, block 3", "odd kernels preserve length"),
  row("data", "Dropout", "0.3", "applied in blocks and head"),
  row("data", "Readout pooling", "center bin || global mean",
      "concatenated -> 2 x width = 256"),
  row("data", "MLP head", "256 -> 192 -> 1, GELU, dropout",
      "scalar IS at window center"),
  row("data", "Nonlinearity / norm", "GELU / BatchNorm1d", ""),
  row("data", "Cell-identity input", "none",
      "specificity carried only by cell-type tracks"),
  row("data", "Trainable parameters", "583,681", "all layers trainable"),

  # ---- B. Training ---------------------------------------------------------
  row("section", "B. Training"),
  row("data", "Optimizer", "AdamW", ""),
  row("data", "Learning rate", "3 x 10^-4", "2-epoch warmup then cosine decay"),
  row("data", "Weight decay", "1 x 10^-3", ""),
  row("data", "Batch size", "256", ""),
  row("data", "Max epochs", "60", ""),
  row("data", "Early stopping", "patience 12", "monitor: validation macro-Pearson"),
  row("data", "Loss", "Huber(beta=1.0) + 0.3 x Pearson",
      "smooth-L1 + correlation-aware term"),
  row("data", "Gradient clipping", "max-norm 1.0", ""),
  row("data", "Mixed precision", "bfloat16 AMP", ""),
  row("data", "Augmentation", "random window reversal (p = 0.5)",
      "IS at center is reversal-invariant"),
  row("data", "Seeds", "42, 13, 99", "3-seed ensemble (prediction average)"),
  row("data", "Framework", "PyTorch 2.11, CUDA 13.0, RTX 5090", ""),

  # ---- C. Inputs & preprocessing ------------------------------------------
  row("section", "C. Inputs and preprocessing"),
  row("data", "Input window", "+/- 700 kb", "1,400 bins at 1 kb resolution"),
  row("data", "Input tracks", "6 bigWig signal channels",
      "coarse-binned, per cell line"),
  row("data", "Prediction target", "10 kb insulation score",
      "at the window center bin"),
  row("data", "Signal scaling", "train-only RobustScaler",
      "fit on training chromosomes (no leakage)"),
  row("data", "Compression", "arcsinh", "heavy-tail stabilization"),
  row("data", "Clipping", "+/- 30", "applied after arcsinh"),
  row("data", "Storage precision", "float32 HDF5", ""),
  row("data", "Target standardization", "z-score", "train-chromosome mean / SD")
))

# ---- Write TSV -------------------------------------------------------------
tsv <- tbl
tsv$Section <- ""
cur <- ""
for (i in seq_len(nrow(tsv))) {
  if (tsv$type[i] == "section") cur <- sub("^[A-C]\\. ", "", tsv$c1[i])
  tsv$Section[i] <- cur
}
tsv_out <- tsv[tsv$type == "data", c("Section", "c1", "c2", "c3")]
names(tsv_out) <- c("Section", "Component", "Setting", "Notes")
write.table(tsv_out, file.path(OUTDIR, "ST1_model_architecture.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

# ---- Geometry --------------------------------------------------------------
n   <- nrow(tbl)
tbl$y <- n - seq_len(n) + 1            # top row highest
ytop <- n; ybot <- 0
# column left edges (x in [0,1])
x1 <- 0.015; x2 <- 0.315; x3 <- 0.600
hero  <- unname(PREDICTED_COL)          # #1F4E79
zebra <- "#F5F7F9"
head_bg <- "#E7ECF0"
rule_col <- "#9AA3AB"

is_sec  <- tbl$type == "section"
is_head <- tbl$type == "colhead"
is_data <- tbl$type == "data"

# background rectangles (row bands)
bands <- data.frame(
  ymin = tbl$y - 1, ymax = tbl$y,
  fill = ifelse(is_sec, hero,
         ifelse(is_head, head_bg,
                ifelse((cumsum(is_data) %% 2) == 1 & is_data, zebra, "white")))
)

p <- ggplot() +
  # row bands
  geom_rect(data = bands, aes(xmin = 0, xmax = 1, ymin = ymin, ymax = ymax),
            fill = bands$fill, colour = NA) +
  # outer + header rules
  annotate("segment", x = 0, xend = 1, y = ytop, yend = ytop,
           linewidth = 0.5, colour = "#2B2B2B") +
  annotate("segment", x = 0, xend = 1, y = ytop - 1, yend = ytop - 1,
           linewidth = 0.4, colour = rule_col) +
  annotate("segment", x = 0, xend = 1, y = ybot, yend = ybot,
           linewidth = 0.5, colour = "#2B2B2B")

# section band separators (thin rule above each section)
sec_y <- tbl$y[is_sec]
for (yy in sec_y)
  p <- p + annotate("segment", x = 0, xend = 1, y = yy, yend = yy,
                    linewidth = 0.3, colour = rule_col)

# ---- Text ------------------------------------------------------------------
TXT <- 2.55   # ~7.3pt
add_txt <- function(p, d, x, col, face = "plain", size = TXT, hj = 0)
  p + annotate("text", x = x, y = d$y - 0.5, label = d$c_, hjust = hj,
               vjust = 0.5, size = size, colour = col, fontface = face,
               family = BASE_FAMILY)

# column header
h <- tbl[is_head, ]; h$c_ <- h$c1
p <- add_txt(p, h, x1, "#1F2A33", "bold", TXT)
h$c_ <- tbl$c2[is_head]; p <- add_txt(p, h, x2, "#1F2A33", "bold", TXT)
h$c_ <- tbl$c3[is_head]; p <- add_txt(p, h, x3, "#1F2A33", "bold", TXT)

# section titles (white bold on hero band)
s <- tbl[is_sec, ]; s$c_ <- s$c1
p <- add_txt(p, s, x1, "white", "bold", TXT + 0.12)

# data cells
d <- tbl[is_data, ]
d$c_ <- d$c1; p <- add_txt(p, d, x1, "#1F2A33", "bold", TXT)
d$c_ <- tbl$c2[is_data]; p <- add_txt(p, d, x2, "#243B53", "plain", TXT)
d$c_ <- tbl$c3[is_data]; p <- add_txt(p, d, x3, "#5A6672", "plain", TXT - 0.12)

p <- p +
  scale_x_continuous(limits = c(0, 1), expand = c(0, 0)) +
  scale_y_continuous(limits = c(ybot - 0.15, ytop + 0.15), expand = c(0, 0)) +
  theme_void() +
  theme(plot.background = element_rect(fill = "white", colour = NA),
        panel.background = element_rect(fill = "white", colour = NA),
        plot.margin = margin(4, 5, 4, 5))

# ---- Save ------------------------------------------------------------------
W <- 180                       # mm (Nature double-column)
H <- 6.3 * n / 2 + 8           # scale height to row count
ok_ragg <- requireNamespace("ragg", quietly = TRUE)
ggsave(file.path(OUTDIR, "ST1_model_architecture.pdf"), p,
       width = W, height = H, units = "mm", device = cairo_pdf, bg = "white")
ggsave(file.path(OUTDIR, "ST1_model_architecture.png"), p,
       width = W, height = H, units = "mm", dpi = 600,
       device = if (ok_ragg) ragg::agg_png else "png", bg = "white")
cat(sprintf("[saved] ST1_model_architecture .pdf/.png  %.0f x %.0f mm  (%d rows)\n",
            W, H, n))
cat(sprintf("[saved] ST1_model_architecture.tsv  (%d data rows)\n", nrow(tsv_out)))
