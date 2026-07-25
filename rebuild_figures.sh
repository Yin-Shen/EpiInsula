#!/usr/bin/env bash
# Re-render every manuscript figure from the data shipped in this package.
# No download, no GPU: the figure-input tables are included.
#
#   bash rebuild_figures.sh              # all twelve items
#   bash rebuild_figures.sh Fig3 SF1     # only the named ones
#   bash rebuild_figures.sh --no-preflight ...   # skip the environment checks
#
# Interpreters (override if they are not on PATH):
#   RSCRIPT     Rscript with the packages in requirements-R.txt   (default: Rscript)
#   PGT_PYTHON  python with matplotlib 3.8.4 for Figure 7          (default: python3)
#   GS          ghostscript, only used by Figure 1 when OUTLINE=1  (default: gs)
#
# Reproducing the published pixels needs the environment the figures were rendered in:
#   R 4.5.3 + ragg (PNG) / cairo (PDF);  matplotlib 3.8.4 for Figure 7;  the Arial font
#   for Figure 1 and Figure 7.  The preflight below checks these and refuses to render a
#   figure that would silently differ.
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export EPIINSULA_ROOT="$PWD"
export PYTHONPATH="$PWD"
R="${RSCRIPT:-Rscript}"
PY="${PGT_PYTHON:-python3}"
RDIR=scripts/deepis_direct/figures_v3_R
OUT="$PWD/figures/main_v3_R"
LOGDIR="$(mktemp -d "${TMPDIR:-/tmp}/epiinsula_figures.XXXXXX")"

declare -A BUILD=(
  [Fig1]="bash $RDIR/build_fig1.sh"
  [Fig2]="$R $RDIR/fig2_prediction.R"
  [Fig3]="$R $RDIR/fig3_comparison.R"
  [Fig4]="$R $RDIR/fig4_interp_clean.R"
  [Fig5]="$R $RDIR/fig5_biology.R"
  [Fig6]="$R $RDIR/fig6_transfer.R"
  [Fig7]="$PY scripts/deepis_direct/fig7_compose.py"
  [SF1]="$R $RDIR/supp_g4.R"
  [SF2]="$R $RDIR/supp_perchrom.R"
  [SF3]="$R $RDIR/supp_ablation.R"
  [ST1]="$R $RDIR/ST1_model_architecture.R"
  [ST2]="$R $RDIR/ST2_provenance.R"
)
ORDER=(Fig1 Fig2 Fig3 Fig4 Fig5 Fig6 Fig7 SF1 SF2 SF3 ST1 ST2)

preflight=1
targets=()
for a in "$@"; do
    case "$a" in
        --no-preflight) preflight=0 ;;
        *) targets+=("$a") ;;
    esac
done
[ ${#targets[@]} -eq 0 ] && targets=("${ORDER[@]}")

needs_r=0; needs_py=0
for t in "${targets[@]}"; do
    [ "$t" = Fig7 ] && needs_py=1 || needs_r=1
done

if [ "$preflight" = 1 ]; then
    echo "preflight"
    fatal=0
    if [ "$needs_r" = 1 ]; then
        if ! command -v "$R" >/dev/null 2>&1; then
            echo "  FAIL  Rscript not found: $R  (set RSCRIPT=/path/to/Rscript)"; fatal=1
        else
            echo "  ok    R          $("$R" -e 'cat(as.character(getRversion()))' 2>/dev/null)"
            miss=$("$R" -e 'p<-c("ggplot2","patchwork","scales","jsonlite","png","tidyr","dplyr");
                            cat(paste(p[!sapply(p,requireNamespace,quietly=TRUE)],collapse=" "))' 2>/dev/null)
            if [ -n "$miss" ]; then echo "  FAIL  missing R packages: $miss  (see requirements-R.txt)"; fatal=1
            else echo "  ok    R packages"; fi
            "$R" -e 'q(status=as.integer(!requireNamespace("ragg",quietly=TRUE)))' 2>/dev/null \
              || echo "  warn  ragg absent: PNGs fall back to the default device and will not match the published rasters"
        fi
    fi
    if [ "$needs_py" = 1 ]; then
        if ! command -v "$PY" >/dev/null 2>&1; then
            echo "  FAIL  python not found: $PY  (set PGT_PYTHON=/path/to/python)"; fatal=1
        else
            v=$("$PY" -c 'import matplotlib;print(matplotlib.__version__)' 2>/dev/null || echo none)
            case "$v" in
                3.8.4) echo "  ok    matplotlib 3.8.4" ;;
                none)  echo "  FAIL  $PY has no matplotlib  (pip install -r requirements-figures.txt)"; fatal=1 ;;
                *)     echo "  FAIL  matplotlib $v; Figure 7 was published with 3.8.4 and other versions"
                       echo "        shift the layout by a few pixels. Install requirements-figures.txt,"
                       echo "        or set EPIINSULA_ALLOW_MPL_MISMATCH=1 to render anyway."; fatal=1 ;;
            esac
            "$PY" - <<'PYEOF' 2>/dev/null || echo "  warn  Arial not available to matplotlib: Figure 7 text will differ from the published figure"
import sys
from matplotlib import font_manager
try:
    font_manager.findfont("Arial", fallback_to_default=False)
except Exception:
    sys.exit(1)
PYEOF
        fi
    fi
    if [ "$needs_r" = 1 ] && command -v "$R" >/dev/null 2>&1; then
        "$R" -e 'if (requireNamespace("systemfonts", quietly=TRUE)) {
                   f <- systemfonts::match_font("Arial")$path
                   cat(if (grepl("rial", f, ignore.case=TRUE)) "  ok    Arial (Figure 1)\n"
                       else paste0("  warn  Arial not found; Figure 1 falls back to ", basename(f), "\n"))
                 }' 2>/dev/null
    fi
    if [ "$fatal" = 1 ]; then
        echo
        echo "aborting: the environment above would produce figures that differ from the published ones."
        echo "re-run with --no-preflight to render anyway."
        exit 1
    fi
    echo
fi

mkdir -p "$OUT"
fail=0
for t in "${targets[@]}"; do
    cmd="${BUILD[$t]:-}"
    if [ -z "$cmd" ]; then echo "unknown target: $t (choose from ${ORDER[*]})"; exit 2; fi
    printf '%-5s ... ' "$t"
    if eval "$cmd" >"$LOGDIR/$t.log" 2>&1; then echo "ok"; else
        echo "FAILED (see $LOGDIR/$t.log)"; fail=1
    fi
done

echo
echo "output: $OUT"
ls -1 "$OUT" 2>/dev/null | grep -E '\.(pdf|png|tsv)$' | sed 's/^/  /'
[ "$fail" = 0 ] && rm -rf "$LOGDIR" || echo "logs kept in $LOGDIR"
exit $fail
