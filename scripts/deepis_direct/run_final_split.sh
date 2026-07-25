#!/bin/bash
# 3-seed confirmation of the CV-selected optimal split:
#   val = chr8 (id 7), test = chr10 / chr16 / chr20 (ids 9 / 15 / 19), autosomes only.
# 4 cells x 3 seeds = 12 runs. Sequential (single GPU). Resumable.
set -u
cd "${EPIINSULA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}" || exit 1
log="logs/final_split_confirm.log"; : > "$log"
echo "[FINAL-START] $(date -u)" >> "$log"
for cell in h1hesc gm12878 imr90 k562; do
  for seed in 42 13 99; do
    tag="FINAL_${cell}"
    if [ -f "results/deepis_direct/${tag}_seed${seed}/summary.json" ]; then
      echo "[skip] ${tag}_seed${seed}" >> "$log"; continue
    fi
    echo "=== ${tag}_seed${seed}  test=chr10/16/20  val=chr8  $(date -u) ===" >> "$log"
    PYTHONPATH=. python3 -m src.deepis_direct.train --cells "$cell" --seed "$seed" --variant win1m \
      --coarse-half-kb 700 --lr 3e-4 --dropout 0.3 --weight-decay 1e-3 --width 128 \
      --patience 12 --val-chroms 7 --test-chroms 9 15 19 --tag "$tag" >> "$log" 2>&1 \
      || echo "[FAILED] ${tag}_seed${seed}" >> "$log"
  done
done
echo "[FINAL-DONE] $(date -u)" >> "$log"
