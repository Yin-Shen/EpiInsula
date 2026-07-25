# Example data

`gm12878_chr1_example.npz` is a 128-window slice of the GM12878 training tensor,
taken from a contiguous stretch of chromosome 1, for trying the model without
downloading and rebuilding the full dataset (~22 GB download, ~71 GB of HDF5).

| Array | Shape | Meaning |
|---|---|---|
| `X` | (128, 6, 1400) | six epigenomic tracks over a ±700 kb window at 1 kb resolution |
| `y` | (128,) | the 10-kb Hi-C insulation score at the window centre |
| `pos` | (128,) | genomic coordinate of each window centre |
| `tracks` | (6,) | track order: ATAC-seq, CTCF, H3K4me1, H3K4me3, H3K27ac, RAD21 |

Channels are the raw stored values; the training pipeline applies the train-only
RobustScaler, then arcsinh compression and clipping at ±30 (`epiinsula/data.py`).

Run `python demo.py` to load it, build the model and run a forward pass.
The full dataset is rebuilt with `download_data.sh` followed by
`scripts/build_dataset.py`; accessions are in `DATA_DOWNLOAD.md`.
