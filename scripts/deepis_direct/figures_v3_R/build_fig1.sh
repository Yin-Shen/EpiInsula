#!/usr/bin/env bash
# Build Figure 1: render with R (Arial via cairo_pdf).
#
# The released Fig1.pdf embeds four Arial subsets, i.e. it is the direct cairo_pdf
# output; the optional ghostscript pass below (OUTLINE=1) converts glyphs to vector
# paths so no font is embedded at all, which some journals prefer.  It is off by
# default so that a plain run reproduces the released file. Idempotent.
set -euo pipefail
DIR="${EPIINSULA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
RS="${RSCRIPT:-Rscript}"
GS="${GS:-gs}"
export EPIINSULA_ROOT="$DIR"
PDF=$DIR/figures/main_v3_R/Fig1.pdf
"$RS" "$DIR/scripts/deepis_direct/figures_v3_R/fig1_overview.R"
if [ "${OUTLINE:-0}" = "1" ]; then
    if ! command -v "$GS" >/dev/null 2>&1; then
        echo "OUTLINE=1 but ghostscript ($GS) not found; leaving fonts embedded." >&2
        exit 1
    fi
    "$GS" -o "$PDF.tmp" -dNoOutputFonts -sDEVICE=pdfwrite -dCompatibilityLevel=1.5 "$PDF" >/dev/null 2>&1
    mv "$PDF.tmp" "$PDF"
    echo "Fig1 rebuilt; fonts outlined to paths (0 embedded fonts)."
else
    echo "Fig1 rebuilt (Arial subsets embedded, as in the released PDF). OUTLINE=1 to outline them."
fi
