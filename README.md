# EpiInsula

Cell-type-specific prediction of the Hi-C insulation score from epigenomic
tracks.

EpiInsula is a 1-D dilated residual convolutional network (583,681 trainable
parameters) that regresses a 10-kb model target derived from the 4DN
diamond-insulation signal (5-kb source bins; 100-kb diamond window) from six
cell-type-specific tracks—ATAC-seq, CTCF, H3K4me1, H3K4me3, H3K27ac and
RAD21—over a ±700-kb window, with one model fitted per cell line.

> **Status:** pre-submission research code. It has not been peer reviewed. No
> tagged release, archival deposit or DOI is claimed for this repository.

## 1. Install

```bash
git clone https://github.com/Yin-Shen/EpiInsula.git
cd EpiInsula
pip install -r requirements.txt
```

Python ≥3.10 and PyTorch ≥2.5 are required. A CUDA GPU is needed for practical
training, not for the example forward pass. `requirements.txt` gives compatible
version ranges; it is not an exact environment lockfile.

## 2. Run the example

```bash
python demo.py
```

`example_data/gm12878_chr1_example.npz` contains 128 real GM12878 chromosome-1
windows with six tracks and measured insulation. With no checkpoint, the demo
uses random weights and is only a tensor/architecture smoke test. With a
reference-training `best.pt`, it reconstructs the saved model, train-only input
scaler, transform and target scale:

```bash
python demo.py --checkpoint results/OOF_F0_gm12878_seed42/best.pt
```

## 3. Build and verify the full processed inputs

The YAML files under `configs/` are data-build manifests, not model-training
configuration files. The training recipe is defined by `epiinsula/model.py`,
`epiinsula/train.py` and `scripts/make_cv_manifest.py`.

```bash
bash download_data.sh                  # core public bigWigs and hg38
export HG38_FA="$PWD/data/raw/reference/hg38.fa"

for cell in h1hesc gm12878 imr90 k562; do
    python scripts/check_data.py \
        --phase-config "configs/inputs_${cell}.yaml" \
        --output "results/logs/check_data_${cell}.json"
done

python scripts/build_window_variant.py --half-window-kb 1000 --variant win1m
python scripts/verify_inputs.py --variant win1m
```

The core download is approximately 24–25 GB and occupies roughly 28 GB after
the FASTA is decompressed; allow at least 30 GB for raw files. A full rebuild
also creates approximately 75 GB (70 GiB) of processed HDF5 files, so at least
110 GB of free space is prudent.

The four merged per-cell configurations resolve to exactly the six epigenomic
channels listed above; sequence-derived channels are explicitly disabled.
Accessions, provider records and download logic are in `DATA_DOWNLOAD.md`. The
checks validate local file presence, readability, chromosome structure, shapes
and sampled finite values; they do not compare portal MD5 values or
independently prove accession identity.

## 4. Train and evaluate

The reported design uses five chromosome-disjoint outer folds, four cell lines
and three seeds (60 fits). Each autosome is held out exactly once; scalers are
fitted only on the training chromosomes.

| fold | validation | held-out test chromosomes |
|---|---|---|
| 0 | chr14 | chr1 chr11 chr15 chr20 chr21 |
| 1 | chr15 | chr2 chr9 chr14 chr19 chr22 |
| 2 | chr16 | chr3 chr8 chr10 chr17 |
| 3 | chr13 | chr4 chr7 chr12 chr18 |
| 4 | chr17 | chr5 chr6 chr13 chr16 |

After the four `win1m` HDF5 files have been built and verified:

```bash
python scripts/make_cv_manifest.py
python scripts/prepare_scalers.py
python scripts/make_freeze_manifest.py
python scripts/run_crossval.py --dry-run --max-jobs 1
python scripts/run_crossval.py
python scripts/analyze_oof.py
```

The generated freeze manifest SHA-256-hashes public source, the 20 exact
fold/cell scaler files and all four processed HDF5 files; HDF5 size and mtime
are also recorded for inexpensive between-job checks. `run_crossval.py`
performs full HDF5 hash checks at queue boundaries, checks the remaining frozen
identities around every expensive job, and refuses incomplete or recipe-
inconsistent prior outputs.

A single reference-CNN fit can also be launched directly:

```bash
python -m epiinsula.train --cells gm12878 --seed 42 --variant win1m \
    --coarse-half-kb 700 --lr 3e-4 --dropout 0.3 --weight-decay 1e-3 \
    --width 128 --patience 12 --input-scaling train_robust \
    --val-chroms 13 --test-chroms 0 10 14 19 20
```

## 5. Comparison controls

All controls use the same six tracks, ±700-kb window, chromosome folds, seeds,
target and held-out loci. The CT-TADB-, preciseTAD- and pTADS-inspired controls
are task adaptations: their inputs, targets and/or output heads differ from the
published methods, so they are not reproductions of the original methods or
their published performance.

```bash
for seed in 13 42 99; do
    python scripts/run_comparisons.py --seed "$seed" --execute
    python scripts/run_tree_methods.py --seed "$seed"
done

python scripts/aggregate_comparisons.py
python scripts/run_classical_ml.py --execute --workers 2
```

`run_comparisons.py` is a plan-only dry run unless `--execute` is supplied.
`run_classical_ml.py` likewise plans by default; after all fold/cell outputs are
present and validated, it aggregates them automatically. The learned and
task-adapted control runners bind outputs to the same freeze manifest and only
resume past checkpoints whose recipe, model state, target rows and coordinates
validate. An independent seed-42 comparison audit is optional and runs only
when an external `--audit-dir` is supplied.

## 6. Regeneration scope and provenance

This Git repository contains the model, data-build code, training/evaluation
entry points, tests and a small example. It does not contain the approximately
24–25 GB core raw download, approximately 75 GB (70 GiB) processed HDF5 files, trained
checkpoints, all out-of-fold predictions or an exact frozen software
environment. Consequently, the commands above are provenance-oriented
regeneration entry points; the repository alone is not evidence that every
reported manuscript number has been independently reproduced.

Reference-CNN run outputs record source hashes, Git commit/dirty state, split
and scaler provenance. `scripts/analyze_oof.py` refuses incomplete, recipe-
inconsistent or split-inconsistent
60-run matrices and reports seedwise raw-insulation metrics, a separately
labeled ensemble summary and per-chromosome diagnostics.

## 7. Test

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests that require the full HDF5 files are skipped when those files are absent.

## 8. Layout

```text
epiinsula/       model, data pipeline, training and comparison architectures
scripts/         build, freeze, cross-validation, evaluation and controls
configs/         base and per-cell data-build manifests
example_data/    128-window public-data slice for the CPU demo
tests/           CPU unit and workflow-contract tests
```

## 9. Citation

A manuscript describing EpiInsula is being prepared for submission. Until a
formal publication citation is available, cite the repository and the exact
Git commit used:

> Jin Y, Chen T, Gao J, Tong M, Xu G, Zhang X, Liu W, Shen Y. EpiInsula:
> calibrated regression of the Hi-C insulation score from cell-type-specific
> epigenomic signal. GitHub repository,
> https://github.com/Yin-Shen/EpiInsula

The default branch is mutable. This repository currently has no tagged release
or archival DOI.

## 10. License

Software is MIT licensed; see `LICENSE`. `DATA_LICENSE.md` explains why that
software license does not replace the original providers' data terms.
