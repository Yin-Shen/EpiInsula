# EpiInsula

EpiInsula predicts a 10-kb Hi-C insulation score from six cell-type-specific
epigenomic tracks: ATAC-seq, CTCF, H3K4me1, H3K4me3, H3K27ac and RAD21. The
model is a 1-D dilated residual convolutional network with 583,681 trainable
parameters and a ±700-kb input window. Separate models are fitted for H1-hESC,
GM12878, IMR-90 and K562.

## Install

```bash
git clone https://github.com/Yin-Shen/EpiInsula.git
cd EpiInsula
pip install -r requirements.txt
```

Python ≥3.10 and PyTorch ≥2.5 are required. Training is designed for a CUDA
GPU; the example forward pass also runs on CPU.

## Quick start

```bash
python demo.py
```

`example_data/gm12878_chr1_example.npz` contains 128 GM12878 chromosome-1
windows with six input tracks and measured insulation. Without a checkpoint,
the demo uses random weights as an architecture smoke test. To load a trained
checkpoint and its saved preprocessing state:

```bash
python demo.py --checkpoint results/OOF_F0_gm12878_seed42/best.pt
```

## Build the processed inputs

The core public download is approximately 24–25 GB. Building the four processed
HDF5 files requires approximately 75 GB (70 GiB), so allow at least 110 GB of
free space. Accessions, provider records and paths are documented in
`DATA_DOWNLOAD.md`.

```bash
bash download_data.sh
export HG38_FA="$PWD/data/raw/reference/hg38.fa"

for cell in h1hesc gm12878 imr90 k562; do
    python scripts/check_data.py \
        --phase-config "configs/inputs_${cell}.yaml" \
        --output "results/logs/check_data_${cell}.json"
done

python scripts/build_window_variant.py --half-window-kb 1000 --variant win1m
python scripts/verify_inputs.py --variant win1m
```

The YAML files under `configs/` define the data inputs. Model and training
settings are implemented in `epiinsula/model.py`, `epiinsula/train.py` and
`scripts/make_cv_manifest.py`. Sequence-derived channels are disabled;
EpiInsula uses only the six epigenomic tracks listed above.

## Train and evaluate

The evaluation uses five chromosome-disjoint outer folds and three seeds. Each
autosome is held out exactly once, and scalers are fitted on training
chromosomes only.

| Fold | Validation | Held-out test chromosomes |
|---|---|---|
| 0 | chr14 | chr1 chr11 chr15 chr20 chr21 |
| 1 | chr15 | chr2 chr9 chr14 chr19 chr22 |
| 2 | chr16 | chr3 chr8 chr10 chr17 |
| 3 | chr13 | chr4 chr7 chr12 chr18 |
| 4 | chr17 | chr5 chr6 chr13 chr16 |

```bash
python scripts/make_cv_manifest.py
python scripts/prepare_scalers.py
python scripts/make_freeze_manifest.py
python scripts/run_crossval.py --dry-run --max-jobs 1
python scripts/run_crossval.py
python scripts/analyze_oof.py
```

The freeze manifest records hashes for source files, fold-specific scalers and
processed HDF5 inputs. The runners verify these identities before accepting or
resuming an output.

A single fit can also be launched directly:

```bash
python -m epiinsula.train --cells gm12878 --seed 42 --variant win1m \
    --coarse-half-kb 700 --lr 3e-4 --dropout 0.3 --weight-decay 1e-3 \
    --width 128 --patience 12 --input-scaling train_robust \
    --val-chroms 13 --test-chroms 0 10 14 19 20
```

## Comparison controls

All controls use the same six tracks, ±700-kb window, chromosome folds, seeds,
target and held-out loci. The comparison models based on CT-TADB, preciseTAD
and pTADS are regression implementations, not reproductions of the published
methods.

```bash
for seed in 13 42 99; do
    python scripts/run_comparisons.py --seed "$seed" --execute
    python scripts/run_tree_methods.py --seed "$seed"
done

python scripts/aggregate_comparisons.py
python scripts/run_classical_ml.py --execute --workers 2
```

`run_comparisons.py` and `run_classical_ml.py` plan jobs by default; execution
requires the flags shown above. Completed outputs are reused only after their
recipe, model state, target rows and coordinates validate.

## Boundary evaluation

`python -m epiinsula.boundary RUN_DIR` is a run-level diagnostic. It selects
local-minimum prominence on the run's validation chromosome and applies that
threshold to its test chromosomes. Its reference calls are minima of the
measured insulation profile.

This command does not reproduce Figure 3B or Supplementary Table S4. Those
analyses use released 4DN Strong and Weak boundary calls, pool the five held-out
folds, and select prominence on the same pooled held-out series that is scored.
The manuscript labels that result a descriptive heldout-selected upper bound.
Its exact generator, full prominence grid and chromosome-separated sensitivity
results are supplied with the article's Source Data and Code archive.

## Reproducibility

Raw downloads, processed HDF5 files, checkpoints and out-of-fold predictions
are not stored in Git. Run outputs record the source commit, working-tree state,
chromosome split and scaler provenance. `scripts/analyze_oof.py` checks the
complete 5-fold × 4-cell-line × 3-seed matrix before reporting pooled,
seed-specific and chromosome-level metrics.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests that require the full HDF5 files are skipped when those files are absent.

## Repository layout

```text
epiinsula/       model, data pipeline and training code
scripts/         data building, evaluation and comparison runners
configs/         base and per-cell data manifests
example_data/    128-window public-data slice for the demo
tests/           unit and workflow-contract tests
```

## Citation

> Jin Y, Chen T, Gao J, Tong M, Xu G, Zhang X, Liu W, Shen Y. EpiInsula:
> calibrated regression of the Hi-C insulation score from cell-type-specific
> epigenomic signal. GitHub repository,
> https://github.com/Yin-Shen/EpiInsula

## License

Software is available under the MIT License. Data remain subject to the terms
of their original providers; see `DATA_LICENSE.md`.
