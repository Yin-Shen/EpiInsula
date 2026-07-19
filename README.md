# EpiInsula

**Cell-type-specific prediction of the Hi-C insulation score from epigenomic tracks.**

![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.0-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![Models](https://img.shields.io/badge/checkpoints-60%20(4%C3%975%C3%973)-informational)

EpiInsula is a compact **1-D dilated residual convolutional network (583,681 parameters)**
that regresses the 10-kb Hi-C **insulation score** from six cell-type-specific epigenomic
tracks — ATAC-seq, CTCF, H3K4me1, H3K4me3, H3K27ac and RAD21 — over a **±700-kb window**,
training **one model per cell line**. It is evaluated by a leakage-controlled,
chromosome-balanced **five-fold out-of-fold** protocol, benchmarked against published
TAD/boundary methods and learned baselines under a single identical contract, and
extended to unseen cell types by a zero-label batch-norm recalibration plus a
1%-label fine-tune.

<p align="center">
  <img src="assets/overview.png" alt="EpiInsula overview: task, model, evaluation and analysis roadmap" width="620">
</p>

## Highlights

- **Leakage-controlled benchmark.** Chromosome-balanced five-fold outer cross-validation
  scores every autosomal bin out-of-fold exactly once, with all input/target scalers fit
  on training chromosomes only. Every reported number uses this estimator.
- **Ranks first in every cell line.** Under one identical contract, EpiInsula beats four
  published TAD/insulation methods (CT-TADB, EpiTADformer, preciseTAD, pTADS) and four
  learned baselines (MLP, SimpleCNN, XGBoost, Ridge) in all four cell lines.
- **Interpretable read-out.** A confidence-interval-bearing leave-one-track-out analysis
  quantifies each track's necessity and corrects magnitude-based saliency.
- **Honest, label-efficient transfer.** Zero-shot transfer to unseen cell types is bounded
  by a model-free biological ceiling; a zero-label batch-norm recalibration plus **1% target
  labels** recover most of within-cell accuracy.

## Results

Cell-internal, out-of-fold pooled Pearson *r* (3-seed prediction average):

| Cell line | EpiInsula | Runner-up (EpiTADformer) |
|-----------|:---------:|:------------------------:|
| H1-hESC   | **0.792** | 0.761 |
| GM12878   | **0.781** | 0.723 |
| IMR-90    | **0.861** | 0.830 |
| K562      | **0.775** | 0.738 |
| **Mean**  | **0.802** | 0.763 |

EpiInsula ranks first among all nine methods in every cell line. Full per-method,
per-chromosome and boundary-F1 comparisons, with paired significance testing, are in the
paper (Figure 3).

## Method at a glance

| | |
|---|---|
| Inputs | 6 epigenomic tracks × 1400 bins (±700 kb, 1 kb/bin) → tensor `(6, 1400)` |
| Target | 10-kb Hi-C insulation score at the window centre |
| Model | 1-D dilated residual CNN, width 128, 8 residual blocks (dilations 1→128), center-bin ‖ global-mean pooling, MLP head |
| Parameters | 583,681 |
| Training | One model per cell line; `lr=3e-4`, `dropout=0.3`, `weight_decay=1e-3` |
| Evaluation | 22 autosomes → 5 chromosome-disjoint folds; 3 seeds {42, 13, 99} = 60 checkpoints |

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

The core model, data pipeline, training, evaluation and cross-cell transfer code live in
`src/`. Train one model on the clean protocol — this writes `best.pt`,
`test_predictions.npz` and `summary.json` under `results/deepis_direct/`:

```bash
python -m src.deepis_direct.train \
    --cells gm12878 --variant win1m --coarse-half-kb 700 \
    --input-scaling train_robust --seed 42
```

Each run reports its out-of-fold metrics in `summary.json`. The numbered scripts in
`scripts/` (`00_…` → `5x_…`) implement the full data-build → train → evaluate →
transfer pipeline (e.g. `10_build_processed.py`, `20_train_baseline.py`,
`30_eval_baseline.py`, `51_eval_transfer_matrix.py`); `configs/` holds the reference
hyperparameters (`width=128`, `dropout=0.3`, `lr=3e-4`, `±700 kb` window).

## Repository layout

```
src/        model, data, training, evaluation and cross-cell transfer code
scripts/    data download and the numbered data → train → evaluate pipeline
configs/    reference configurations and data accessions
assets/     overview figure and documentation assets
```

## Citation

If you use EpiInsula, please cite:

> Jin Y\*, Chen T\*, Gao J, Tong M, Xu G, Zhang X, Liu W†, Shen Y†.
> *EpiInsula: reproducible cell-type-specific prediction of the Hi-C insulation
> score from epigenomic tracks, with a biology-bounded, label-efficient extension
> to unseen cell types.* (2026). *(\* equal contribution; † corresponding authors)*

## License

Released under the MIT License — see [LICENSE](LICENSE).
