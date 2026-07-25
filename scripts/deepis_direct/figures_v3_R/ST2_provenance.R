# =============================================================================
# ST2 — Data provenance supplementary table (EpiInsula)
# Renders a clean, grouped provenance table (ggplot2, white bg, theme palette)
# to figures/main_v3_R/ST2_data_provenance.{pdf,png} and writes a companion .tsv.
#
# All accessions are transcribed from the frozen project provenance shipped with
# this package, reports/clean_data_manifest_20260626.json, whose companion
# reports/md5_verify_28files_20260626.json records the 28/28 MD5 match against the
# official files, and from data/raw/ filenames.
# Insulation-target source mcool accessions and the 4DN insulation workflow are
# the project's known 4DN provenance. Nothing is fabricated; the only
# "TBD"-style entries would be marked explicitly (none required here).
# =============================================================================
EPIINSULA_ROOT <- Sys.getenv("EPIINSULA_ROOT", unset = normalizePath("."))
suppressMessages({
  library(ggplot2)
  library(grid)
})
source(file.path(EPIINSULA_ROOT, "scripts/deepis_direct/figures_v3_R/figure_theme.R"))

OUTDIR <- file.path(EPIINSULA_ROOT, "figures/main_v3_R")
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)

# ---- Provenance data (verified) -------------------------------------------
# Helper to build a row
row <- function(category, cell, feature, repo, accession, assembly,
                note_full = "", note_sym = "") {
  data.frame(category, cell, feature, repository = repo, accession,
             assembly, note_full, note_sym, stringsAsFactors = FALSE)
}

CAT_INPUT  <- "Model input epigenomic tracks (six per cell line)"
CAT_TARGET <- "Insulation-score training target (4DN in situ Hi-C)"
CAT_BOUND  <- "Genome-wide TAD boundary annotations (4DN)"
CAT_CASE   <- "Higher-resolution Micro-C (Fig. 5B resolution control)"

VER <- "MD5 verified"

# --- Section A: six input tracks per cell (channel order ATAC,CTCF,H3K4me1,H3K4me3,H3K27ac,RAD21)
inputs <- rbind(
  # H1-hESC
  row(CAT_INPUT, "H1-hESC", "ATAC-seq",         "4DN",    "4DNFICPNO4M5", "GRCh38", VER),
  row(CAT_INPUT, "H1-hESC", "CTCF ChIP-seq",    "ENCODE", "ENCFF038RVZ",  "GRCh38", VER),
  row(CAT_INPUT, "H1-hESC", "H3K4me1 ChIP-seq", "4DN",    "4DNFIDPEPJ5B", "GRCh38", VER),
  row(CAT_INPUT, "H1-hESC", "H3K4me3 ChIP-seq", "4DN",    "4DNFIQP1BBB3", "GRCh38", VER),
  row(CAT_INPUT, "H1-hESC", "H3K27ac ChIP-seq", "4DN",    "4DNFIRN137C9", "GRCh38", VER),
  row(CAT_INPUT, "H1-hESC", "RAD21 ChIP-seq",   "ENCODE", "ENCFF791XXJ",  "GRCh38", VER),
  # GM12878
  row(CAT_INPUT, "GM12878", "ATAC-seq",         "ENCODE", "ENCFF603BJO", "GRCh38", VER),
  row(CAT_INPUT, "GM12878", "CTCF ChIP-seq",    "ENCODE", "ENCFF734CUT", "GRCh38", VER),
  row(CAT_INPUT, "GM12878", "H3K4me1 ChIP-seq", "ENCODE", "ENCFF564KBE", "GRCh38", VER),
  row(CAT_INPUT, "GM12878", "H3K4me3 ChIP-seq", "ENCODE", "ENCFF287HAO", "GRCh38", VER),
  row(CAT_INPUT, "GM12878", "H3K27ac ChIP-seq", "ENCODE", "ENCFF469WVA", "GRCh38", VER),
  row(CAT_INPUT, "GM12878", "RAD21 ChIP-seq",   "ENCODE", "ENCFF571ZJJ", "GRCh38", VER),
  # IMR-90
  row(CAT_INPUT, "IMR-90", "ATAC-seq",         "ENCODE", "ENCFF282RNO", "GRCh38",
      "IMR-90 ATAC-seq is a nuclear-fraction preparation (ENCSR200OML), not standard whole-cell; retained and flagged. MD5 verified.",
      "†"),
  row(CAT_INPUT, "IMR-90", "CTCF ChIP-seq",    "ENCODE", "ENCFF105FHL", "GRCh38", VER),
  row(CAT_INPUT, "IMR-90", "H3K4me1 ChIP-seq", "ENCODE", "ENCFF221MJG", "GRCh38", VER),
  row(CAT_INPUT, "IMR-90", "H3K4me3 ChIP-seq", "ENCODE", "ENCFF376ZIM", "GRCh38", VER),
  row(CAT_INPUT, "IMR-90", "H3K27ac ChIP-seq", "ENCODE", "ENCFF699OAR", "GRCh38", VER),
  row(CAT_INPUT, "IMR-90", "RAD21 ChIP-seq",   "ENCODE", "ENCFF048PZI", "GRCh38", VER),
  # K562
  row(CAT_INPUT, "K562", "ATAC-seq",         "ENCODE", "ENCFF754EAC", "GRCh38", VER),
  row(CAT_INPUT, "K562", "CTCF ChIP-seq",    "ENCODE", "ENCFF979PWH", "GRCh38", VER),
  row(CAT_INPUT, "K562", "H3K4me1 ChIP-seq", "ENCODE", "ENCFF607SUJ", "GRCh38", VER),
  row(CAT_INPUT, "K562", "H3K4me3 ChIP-seq", "ENCODE", "ENCFF253TOF", "GRCh38", VER),
  row(CAT_INPUT, "K562", "H3K27ac ChIP-seq", "ENCODE", "ENCFF381NDD", "GRCh38", VER),
  row(CAT_INPUT, "K562", "RAD21 ChIP-seq",   "ENCODE", "ENCFF320RTQ", "GRCh38", VER)
)

# --- Section B: insulation-score target. Accession = source in situ Hi-C mcool.
tnote <- "cooltools 0.2.0 insulation (4DN workflow 4DNWFDKENGO6): 5-kb balanced Hi-C, 100-kb window; aggregated to 10-kb bins for training."
target <- rbind(
  row(CAT_TARGET, "H1-hESC", "in situ Hi-C → insulation score", "4DN", "4DNFI82R42AD", "GRCh38", paste(tnote, "Derived 4DN IS bigWig: 4DNFIUK3UVZX."), "‡"),
  row(CAT_TARGET, "GM12878", "in situ Hi-C → insulation score", "4DN", "4DNFIXVAKX9Q", "GRCh38", paste(tnote, "Derived 4DN IS bigWig: 4DNFIUNXO8CU."), "‡"),
  row(CAT_TARGET, "IMR-90",  "in situ Hi-C → insulation score", "4DN", "4DNFIJTOIGOI", "GRCh38", paste(tnote, "Derived 4DN IS bigWig: 4DNFIZFI8U3R."), "‡"),
  row(CAT_TARGET, "K562",    "in situ Hi-C → insulation score", "4DN", "4DNFI18UHVRO", "GRCh38", paste(tnote, "Derived 4DN IS bigWig: 4DNFIXU7QLG6."), "‡")
)

# --- Section C removed: TAD boundaries are called from the MEASURED insulation
#     score itself (local minima, self-reference); no external boundary annotation
#     is used, so no boundary-annotation accessions are listed.

# --- Section D: higher-resolution case-study Micro-C (GSE225201, hg38)
casehic <- row(CAT_CASE, "GM12878", "Micro-C", "GEO",
               "GSE225201", "hg38",
               "Bulk GM12878 Micro-C; higher-resolution contact map used only as the resolution control at the Fig. 5B locus.",
               "§")

dat <- rbind(inputs, target, casehic)

# Cell colour and canonical order
dat$cell <- factor(dat$cell, levels = CELL_LEVELS)

# ---- Write the machine-readable TSV (self-contained; full note text) -------
tsv <- data.frame(
  category   = dat$category,
  cell_line  = as.character(dat$cell),
  feature    = dat$feature,
  repository = dat$repository,
  accession  = dat$accession,
  assembly   = dat$assembly,
  note       = dat$note_full,
  stringsAsFactors = FALSE
)
tsv_path <- file.path(OUTDIR, "ST2_data_provenance.tsv")
write.table(tsv, tsv_path, sep = "\t", quote = FALSE, row.names = FALSE)
message("[saved] ", tsv_path)

# ---- Build the table figure geometry ---------------------------------------
# Column x-anchors in a 0..100 canvas (left band + 6 text columns)
COLX <- c(cell = 3.2, feature = 15.0, repo = 41.0, acc = 52.5, asm = 78.0, note = 90.0)
COL_HDR <- c(cell = "Cell line", feature = "Assay / feature", repo = "Repository",
             acc = "Accession", asm = "Assembly", note = "Notes")
XPAD_L <- 1.2; XPAD_R <- 99.2
band_w <- 1.4               # left cell-colour band width
row_h  <- 1.0               # unit row height (data units)

# Assemble a render list top-to-bottom: title area handled by y max.
# We iterate: for each category -> a section header row, then its data rows.
cats <- c(CAT_INPUT, CAT_TARGET, CAT_CASE)

render <- data.frame()
y <- 0
seg <- list()     # colour band segments
addrow <- function(type, y, ...) {
  render <<- rbind(render, data.frame(type = type, y = y, ..., stringsAsFactors = FALSE))
}

# header (column titles) at top
HEADER_Y <- y
y <- y - 1.4

first_section <- TRUE
for (ct in cats) {
  sub <- dat[dat$category == ct, ]
  # section header band
  y <- y - 0.5
  addrow("section", y, label = ct, cell = NA, feature = NA, repo = NA,
         acc = NA, asm = NA, note = NA)
  sec_y <- y
  y <- y - 1.35
  # data rows
  for (i in seq_len(nrow(sub))) {
    r <- sub[i, ]
    addrow("data", y,
           label = NA,
           cell = as.character(r$cell), feature = r$feature, repo = r$repository,
           acc = r$accession, asm = r$assembly, note = r$note_sym)
    y <- y - 1.12
  }
  first_section <- FALSE
}

ymin <- y - 0.4
ymax <- HEADER_Y + 1.2

# split render frame
hd  <- render[render$type == "section", ]
dd  <- render[render$type == "data", ]

# cell colour per data row
cell_col_for <- function(cc) ifelse(is.na(cc) | !(cc %in% names(CELL_COLS)),
                                    "#8A8A8A", CELL_COLS[cc])
dd$col <- cell_col_for(dd$cell)

# alternating background stripe per data row (very light)
dd$bg <- ifelse(seq_len(nrow(dd)) %% 2 == 0, "#FFFFFF", "#F6F8FA")

RH <- 1.12   # visual row band height
SH <- 1.35   # section band height

p <- ggplot() +
  coord_cartesian(xlim = c(0, 100), ylim = c(ymin, ymax), expand = FALSE, clip = "off") +
  # data row background stripes
  geom_rect(data = dd,
            aes(xmin = XPAD_L, xmax = XPAD_R, ymin = y - RH/2, ymax = y + RH/2),
            fill = dd$bg, colour = NA) +
  # left cell-colour band
  geom_rect(data = dd,
            aes(xmin = XPAD_L, xmax = XPAD_L + band_w, ymin = y - RH/2, ymax = y + RH/2),
            fill = dd$col, colour = NA) +
  # section header band
  geom_rect(data = hd,
            aes(xmin = XPAD_L, xmax = XPAD_R, ymin = y - SH/2, ymax = y + SH/2),
            fill = "#1F4E79", colour = NA)

# section header text
p <- p + geom_text(data = hd, aes(x = XPAD_L + 1.4, y = y, label = label),
                   hjust = 0, vjust = 0.5, colour = "white",
                   size = (BASE_SIZE + 0.2)/.pt, fontface = "bold")

# column header row (bold, dark)
hdr <- data.frame(x = as.numeric(COLX), lab = unname(COL_HDR),
                  hj = c(0, 0, 0, 0, 0, 0))
p <- p +
  geom_text(data = hdr, aes(x = x, y = HEADER_Y, label = lab, hjust = hj),
            vjust = 0.5, colour = "#1A1A1A", size = (BASE_SIZE + 0.2)/.pt,
            fontface = "bold") +
  annotate("segment", x = XPAD_L, xend = XPAD_R, y = HEADER_Y - 0.85,
           yend = HEADER_Y - 0.85, linewidth = 0.5, colour = "#1A1A1A")

# data cell text
mono <- "mono"
txt <- function(colkey, hj = 0, family = BASE_FAMILY, face = "plain", colour = "#222222") {
  geom_text(data = dd, aes(x = COLX[[colkey]], y = y, label = .data[[colkey]]),
            hjust = hj, vjust = 0.5, family = family, fontface = face,
            colour = colour, size = (BASE_SIZE - 0.6)/.pt)
}
p <- p +
  # cell line in its colour, bold
  geom_text(data = dd, aes(x = COLX[["cell"]], y = y, label = cell),
            hjust = 0, vjust = 0.5, colour = dd$col, fontface = "bold",
            size = (BASE_SIZE - 0.4)/.pt) +
  txt("feature") +
  txt("repo") +
  geom_text(data = dd, aes(x = COLX[["acc"]], y = y, label = acc),
            hjust = 0, vjust = 0.5, family = mono, colour = "#111111",
            size = (BASE_SIZE - 0.6)/.pt) +
  txt("asm", colour = "#555555") +
  geom_text(data = dd, aes(x = COLX[["note"]], y = y, label = note),
            hjust = 0, vjust = 0.5, colour = "#333333",
            size = (BASE_SIZE - 0.2)/.pt)

# ---- Footnotes below the table ---------------------------------------------
foot <- c(
  "†  IMR-90 ATAC-seq (ENCFF282RNO, ENCSR200OML) is a nuclear-fraction preparation, not standard whole-cell; retained and flagged.",
  "‡  Insulation score from cooltools 0.2.0 (4DN workflow 4DNWFDKENGO6): 5-kb balanced in situ Hi-C, 100-kb window; provided as a 4DN insulation",
  "     bigWig (H1-hESC 4DNFIUK3UVZX, GM12878 4DNFIUNXO8CU, IMR-90 4DNFIZFI8U3R, K562 4DNFIXU7QLG6) and aggregated to 10-kb bins for training.",
  "§  GM12878 bulk Micro-C (GSE225201), assembly hg38, 1-kb resolution. Used only as the higher-resolution control at the Fig. 5B locus; same cell",
  "All model-input and target files were MD5-checked against official ENCODE / 4DN checksums (28/28 match). Assembly GRCh38 (hg38) unless noted.",
  "     type as the training Hi-C, so it controls for resolution and restriction protocol, not for cell type or laboratory.",
  "EpiInsula uses the six input tracks (ATAC-seq, CTCF, H3K4me1, H3K4me3, H3K27ac, RAD21) to predict the 10-kb insulation score derived from 4DN in situ Hi-C."
)
fy0 <- ymin + 0.15
foot_df <- data.frame(x = XPAD_L, y = fy0 - (seq_along(foot) - 1) * 0.92,
                      lab = foot)
# extend lower limit to fit footnotes
ymin2 <- min(foot_df$y) - 0.7
p <- p + coord_cartesian(xlim = c(0, 100), ylim = c(ymin2, ymax),
                         expand = FALSE, clip = "off")
p <- p + geom_text(data = foot_df, aes(x = x, y = y, label = lab),
                   hjust = 0, vjust = 1, colour = "#444444",
                   size = (BASE_SIZE - 1.4)/.pt)

# title
p <- p + annotate("text", x = XPAD_L, y = ymax - 0.2,
                  label = "Supplementary Table S2  |  Data provenance and accession numbers",
                  hjust = 0, vjust = 1, fontface = "bold",
                  size = (TITLE_SIZE + 0.5)/.pt, colour = "#1A1A1A")

p <- p +
  theme_void() +
  theme(plot.background  = element_rect(fill = "white", colour = NA),
        panel.background = element_rect(fill = "white", colour = NA),
        plot.margin = margin(6, 8, 4, 8))

# ---- Save (600 dpi PNG + vector PDF) ---------------------------------------
W_MM <- 210
H_MM <- 250
pdf_path <- file.path(OUTDIR, "ST2_data_provenance.pdf")
png_path <- file.path(OUTDIR, "ST2_data_provenance.png")
ggsave(pdf_path, p, width = W_MM, height = H_MM, units = "mm",
       device = cairo_pdf, bg = "white")
ok_ragg <- requireNamespace("ragg", quietly = TRUE)
ggsave(png_path, p, width = W_MM, height = H_MM, units = "mm", dpi = 600,
       device = if (ok_ragg) ragg::agg_png else "png", bg = "white")
message("[saved] ", png_path, " (+ .pdf)  ", W_MM, "x", H_MM, " mm")
