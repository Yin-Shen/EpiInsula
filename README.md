# EpiInsula

**Cell-type-specific prediction of the Hi-C insulation score from epigenomic tracks.**

EpiInsula is a compact 1-D dilated residual convolutional network (583,681
parameters) that regresses the 10-kb Hi-C insulation score (IS) from six
cell-type-specific epigenomic tracks — ATAC-seq, CTCF, H3K4me1, H3K4me3, H3K27ac and
RAD21 — over a ±700-kb window, training one model per cell line. It is evaluated by a
leakage-controlled, chromosome-balanced five-fold out-of-fold protocol, benchmarked
against published TAD/boundary methods and learned baselines under a single identical
contract, and extended to unseen cell types by a zero-label batch-norm recalibration
plus a 1%-label fine-tune.

## Installation

```bash
git clone https://github.com/Yin-Shen/EpiInsula.git
cd EpiInsula
pip install -r requirements.txt
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.0 (a CUDA GPU is recommended for training).

## Data

Input epigenomic tracks are obtained from ENCODE and the insulation-score target is
derived from 4D Nucleome Hi-C contact matrices. Accessions for all four cell lines
(H1-hESC, GM12878, IMR-90, K562) are listed in `configs/` and in Supplementary
Table S2 of the paper. Download and preprocess with:

```bash
bash scripts/download_data.sh
```

## Usage

The core model, data pipeline, training, evaluation and cross-cell transfer code live
in `src/`. Typical entry points:

```bash
# Train one model per cell line (clean five-fold out-of-fold, train-only scalers)
python -m src.deepis_direct.train --cell gm12878 --input-scaling train_robust

# Evaluate / predict
python -m src.eval.evaluate --cell gm12878
```

The numbered scripts in `scripts/` (`00_…` → `4x_…`) implement the full
data-build → train → evaluate pipeline; `configs/` holds the reference
hyperparameters (`width=128`, `dropout=0.3`, `lr=3e-4`, `±700 kb` window).

## Repository layout

```
src/        model, data, training, evaluation and cross-cell transfer code
scripts/    data download and the numbered data→train→evaluate pipeline
configs/    reference configurations and data accessions
```

## Citation

If you use EpiInsula, please cite:

> Jin Y\*, Chen T\*, Gao J, Tong M, Xu G, Liu W†, Shen Y†.
> *EpiInsula: reproducible cell-type-specific prediction of the Hi-C insulation
> score from epigenomic tracks, with a biology-bounded, label-efficient extension
> to unseen cell types.* (2026). *(\* equal contribution; † corresponding authors)*

## License

Released under the MIT License — see [LICENSE](LICENSE).
