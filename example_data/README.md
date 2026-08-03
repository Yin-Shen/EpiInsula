# Example data

`gm12878_chr1_example.npz` is a 128-window slice of the processed GM12878 tensor,
taken from a contiguous stretch of chromosome 1, for trying the model without
downloading and rebuilding the full dataset (~24–25 GB core download and
~75 GB/70 GiB of HDF5).

| Array | Shape | Meaning |
|---|---|---|
| `X` | (128, 6, 1400) | six epigenomic tracks over a ±700 kb window at 1 kb resolution |
| `y` | (128,) | 4DN diamond-insulation signal averaged over the 10-kb target bin |
| `pos` | (128,) | genomic start coordinate of each 10-kb target bin |
| `tracks` | (6,) | track order: ATAC-seq, CTCF, H3K4me1, H3K4me3, H3K27ac, RAD21 |

Channels are values in the build-time-scaled HDF5 coordinate, before runtime
train-only standardization. The training pipeline applies a second train-only
RobustScaler (which cancels the earlier affine coordinate), then arcsinh
compression and clipping at ±30 (`epiinsula/data.py`).

The slice contains 128 consecutive 10-kb bins on GM12878 chromosome 1. Bin
starts run from 110,940,000 through 112,210,000; the corresponding centers are
110,945,000 through 112,215,000 (GRCh38). Track accessions are ENCFF603BJO,
ENCFF734CUT, ENCFF564KBE, ENCFF287HAO, ENCFF469WVA and ENCFF571ZJJ; the target
accession is 4DNFIUNXO8CU. The file SHA-256 is
`d1a2912fb1bddc96218036b8abd765cf39c8d3bd3dafa9633ccae32aa7753104`.
See `DATA_LICENSE.md` for the distinction between the software license and
source-data reuse terms.

Run `python demo.py` to load it, build the model and run a forward pass.
The full dataset is rebuilt with `download_data.sh`, then
`python scripts/build_window_variant.py --half-window-kb 1000 --variant win1m`;
accessions are in `DATA_DOWNLOAD.md`. From that HDF5, the committed example is
recreated with `python scripts/extract_example.py --overwrite`; the script
validates the channel order, coordinates and center crop before writing.
