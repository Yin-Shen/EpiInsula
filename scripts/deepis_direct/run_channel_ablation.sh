#!/bin/bash
# Channel ablation on the single-split lane (val=chr8, test=chr10/16/20, i.e. chrom
# ids 9/15/19 -- MUST match run_final_split.sh's ids exactly, not run_alt_split.sh's).
#
# Routes:
#   RAD21-out, CTCF-out, ATAC-out, histones-out : 4 cells x 3 seeds {42,13,99}
# Total 48 runs.  (An earlier revision of this header described ATAC-out and
# histones-out as single-seed; those arms were subsequently completed at three
# seeds, which is what results/deepis_direct/revision/channel_ablation.json stores.) Sequential (single GPU). Resumable (skips done runs).
#
# Prereq: scripts/deepis_direct/build_ablation_caches.py must have been run once
# so each route's channel-subset cache exists (avoids a slow uncached ~19GB H5
# fancy-index read per run).
set -u
cd "${EPIINSULA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}" || exit 1
VAL=7
TEST="9 15 19"
CELLS="h1hesc gm12878 imr90 k562"

log="logs/channel_ablation.log"; : > "$log"
echo "[ABLATION-START] $(date -u)" >> "$log"

run_one() {
  local route="$1" seed="$2" cell="$3"; shift 3
  local drop_args=("$@")
  local tag="ABL_${route}_${cell}"
  if [ -f "results/deepis_direct/${tag}_seed${seed}/summary.json" ]; then
    echo "[skip] ${tag}_seed${seed}" >> "$log"; return
  fi
  echo "=== ${tag}_seed${seed}  drop=[${drop_args[*]}]  test=chr10/16/20  val=chr8  $(date -u) ===" >> "$log"
  PYTHONPATH=. python3 -m src.deepis_direct.train --cells "$cell" --seed "$seed" --variant win1m \
    --coarse-half-kb 700 --lr 3e-4 --dropout 0.3 --weight-decay 1e-3 --width 128 \
    --patience 12 --val-chroms $VAL --test-chroms $TEST --tag "$tag" \
    --drop-channel "${drop_args[@]}" >> "$log" 2>&1 \
    || echo "[FAILED] ${tag}_seed${seed}" >> "$log"
}

# 3-seed routes (the two paper "selling point" channels)
for cell in $CELLS; do
  for seed in 42 13 99; do
    run_one "RAD21out" "$seed" "$cell" RAD21
    run_one "CTCFout" "$seed" "$cell" CTCF
  done
done

# 1-seed exploratory routes
for cell in $CELLS; do
  run_one "ATACout" 42 "$cell" ATAC-seq
  run_one "histonesout" 42 "$cell" H3K4me1 H3K4me3 H3K27ac
done

echo "[ABLATION-DONE] $(date -u)" >> "$log"
