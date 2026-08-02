# EpiInsula

Cell-type-specific prediction of the Hi-C insulation score from epigenomic tracks.

A compact 1-D dilated residual convolutional network (583 681 parameters) regresses the
10-kb Hi-C insulation score from six cell-type-specific epigenomic tracks — ATAC-seq, CTCF,
H3K4me1, H3K4me3, H3K27ac and RAD21 — over a ±700 kb window, one model per cell line.

## 1. Install

```bash
git clone https://github.com/Yin-Shen/EpiInsula.git
cd EpiInsula
pip install -r requirements.txt
```

Python ≥ 3.10 and PyTorch ≥ 2.1. A CUDA GPU is needed for training, not for inference.

## 2. Try it on the example data

```bash
python demo.py
```

`example_data/gm12878_chr1_example.npz` holds 128 real windows from GM12878 chromosome 1
(6 tracks × 1400 bins, plus the measured insulation score). `demo.py` loads it, builds the
network and runs a forward pass. Pass `--checkpoint` to use trained weights.

## 3. Build the full dataset

```bash
bash download_data.sh                  # ENCODE + 4DN bigWigs and hg38 (~22 GB)
export HG38_FA="$PWD/data/raw/reference/hg38.fa"
python scripts/check_data.py           # channels, chromosome naming, indices
python scripts/build_dataset.py --config configs/base.yaml \
       --phase-config configs/inputs_gm12878.yaml
python scripts/build_window_variant.py --half-window-kb 1000 --variant win1m
```

Accessions for every track and cell line are in `DATA_DOWNLOAD.md`.

## 4. Train and evaluate

Training uses a leakage-controlled protocol: the 22 autosomes are split into five
chromosome-disjoint outer folds, every autosomal bin is scored out-of-fold exactly once, and
all input and target scalers are fitted on training chromosomes only.

Every autosome is held out exactly once:

| fold | validation | held-out test chromosomes |
|---|---|---|
| 0 | chr14 | chr1 chr11 chr15 chr20 chr21 |
| 1 | chr15 | chr2 chr9 chr14 chr19 chr22 |
| 2 | chr16 | chr3 chr8 chr10 chr17 |
| 3 | chr13 | chr4 chr7 chr12 chr18 |
| 4 | chr17 | chr5 chr6 chr13 chr16 |

```bash
python scripts/make_cv_manifest.py     # 4 cell lines x 5 folds x 3 seeds = 60 runs
python scripts/prepare_scalers.py      # train-only scalers, per fold and cell line
python scripts/run_crossval.py         # executes the queue, resumable
python scripts/analyze_oof.py          # pooled out-of-fold metrics
```

A single run, for reference:

```bash
python -m epiinsula.train --cells gm12878 --seed 42 --variant win1m \
    --coarse-half-kb 700 --lr 3e-4 --dropout 0.3 --weight-decay 1e-3 --width 128 \
    --patience 12 --input-scaling train_robust --val-chroms 13 --test-chroms 0 10 14 19 20
```

The seven comparison methods are run by three scripts, all over the identical input,
folds, seeds and target, so that any difference reflects the method and not the data:

```bash
python scripts/run_comparisons.py     # CT-TADB, MLP, SimpleCNN  (neural, same stem/head)
python scripts/run_tree_methods.py    # preciseTAD, pTADS        (random forest / LASSO)
python scripts/run_classical_ml.py    # XGBoost, Ridge           (window summary features)
```

CT-TADB, preciseTAD and pTADS are reimplementations of published methods under this
shared input contract, not reproductions of those methods on their own published tasks.


## 5. Layout

```
epiinsula/       model, data pipeline, training, comparison architectures
scripts/         dataset build, cross-validation, evaluation, comparison methods
configs/         base configuration and the per-cell input manifests
example_data/    a 128-window slice for trying the model without the full download
tests/           unit tests (python -m pytest tests -q)
```

## 6. Citation

A manuscript describing EpiInsula is under review. Citation details will be
added here once the paper is published.

Until then, please cite this repository:

> Jin Y, Chen T, Gao J, Tong M, Xu G, Zhang X, Liu W, Shen Y.
> EpiInsula: calibrated regression of the Hi-C insulation score from
> cell-type-specific epigenomic signal. GitHub repository,
> https://github.com/Yin-Shen/EpiInsula


## 7. Reproducing the reported numbers

The out-of-fold predictions are written once per cell line, fold and seed, and every
reported metric is computed from those files, so a number in the paper can be traced back
to the run that produced it:

```bash
python scripts/analyze_oof.py         # pooled out-of-fold metrics, per cell line and seed
python scripts/verify_dataset.py      # dataset integrity: shapes, indices, scaler provenance
python scripts/verify_inputs.py       # input channels against the accession manifest
```

Correlation coefficients are computed at full precision and rounded once, to three decimal
places, at the point of reporting. Percentages formed from two reported values are computed
from those reported values, so the arithmetic in the paper can be reproduced by hand.

## 8. Release and archiving

Tagged releases correspond to manuscript versions. For citation of a fixed state of this
code, use the archived snapshot rather than the branch head: releases are deposited and the
resulting DOI is listed on the release page.

## 9. License

MIT — see [LICENSE](LICENSE).
