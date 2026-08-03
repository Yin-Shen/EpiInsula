# EpiInsula — data download manifest

> Every raw bigWig comes from a public repository (ENCODE and the 4D Nucleome Data Portal).
> Listed below are the exact accessions and provider records for all input tracks, the target
> insulation score (IS) and the reference genome, for all four cell lines.
>
> One-shot download: `bash download_data.sh` (fetches the 28 core bigWigs and hg38 FASTA).
> For 4DN files, the script queries each record's metadata and downloads its current public
> `open_data_url`; the portal's `/@@download/` form is not used because it returns HTTP 403.
> Local validation is a separate step described in section 5; no portal MD5 is claimed.
>
> Transfer volume is approximately **24–25 GB** for the core files. Keeping both the compressed
> and decompressed FASTA brings the raw footprint to roughly **28 GB**; allow at least 30 GB.
> Building the four processed HDF5 files requires about another 75 GB (70 GiB). The optional
> genome-browser contact matrices total approximately **31.3 GB**; see section 4.
>
> **The model reads six tracks per cell line**: ATAC-seq, CTCF, H3K4me1, H3K4me3, H3K27ac and
> RAD21 (one RAD21 track per cell line). Legacy alternative-cohesin files are intentionally
> excluded: they are not referenced by the current configs or a reproducible public ablation.

---

## 0. Directory layout

The minimum expected layout is:

```
data/raw/
├── H1-hESC/
│   ├── H1-hESC_ATAC-seq_4DNFICPNO4M5.bw
│   ├── H1-hESC_CTCF_ENCFF038RVZ.bigWig
│   ├── H1-hESC_H3K27ac_4DNFIRN137C9.bw
│   ├── H1-hESC_H3K4me1_4DNFIDPEPJ5B.bw
│   ├── H1-hESC_H3K4me3_4DNFIQP1BBB3.bw
│   ├── H1-hESC_IS_4DNFIUK3UVZX.bw         # target IS
│   └── cohesin/
│       └── ENCFF791XXJ.bigWig             # RAD21 (ENCSR000BLD pooled) — model input
├── GM12878/
│   ├── GM12878_ATAC-seq_ENCFF603BJO.bw
│   ├── GM12878_CTCF_ENCFF734CUT.bw
│   ├── GM12878_H3K27ac_ENCFF469WVA.bw
│   ├── GM12878_H3K4me1_ENCFF564KBE.bw
│   ├── GM12878_H3K4me3_ENCFF287HAO.bw
│   ├── GM12878_IS_4DNFIUNXO8CU.bw
│   └── cohesin/
│       └── ENCFF571ZJJ.bigWig             # RAD21, bio-rep[1,2] pooled — model input
├── IMR-90/
│   ├── IMR-90_ATAC-seq_ENCFF282RNO.bw
│   ├── IMR-90_CTCF_ENCFF105FHL.bw
│   ├── IMR-90_H3K27ac_ENCFF699OAR.bw
│   ├── IMR-90_H3K4me1_ENCFF221MJG.bw
│   ├── IMR-90_H3K4me3_ENCFF376ZIM.bw
│   ├── IMR-90_IS_4DNFIZFI8U3R.bw
│   └── cohesin/
│       └── ENCFF048PZI.bigWig             # RAD21, bio-rep[1,2] pooled — model input
└── K562/
    ├── K562_ATAC-seq_ENCFF754EAC.bigWig
    ├── K562_CTCF_ENCFF979PWH.bw
    ├── K562_H3K27ac_ENCFF381NDD.bw
    ├── K562_H3K4me1_ENCFF607SUJ.bw
    ├── K562_H3K4me3_ENCFF253TOF.bw
    ├── K562_IS_4DNFIXU7QLG6.bw
    └── cohesin/
        └── ENCFF320RTQ.bigWig             # RAD21 (bio-rep1) — model input

data/raw/reference/
├── hg38.fa.gz                              # downloaded archive, retained by gunzip -k
├── hg38.fa                                 # ~3.3 GB uncompressed
└── hg38.fa.fai                             # required FASTA index
```

---

## 1. Input tracks (five epigenomic marks + RAD21 + the target IS, per cell line)

### 1.1 H1-hESC

| Track | Accession | Source | Provider record |
|---|---|---|---|
| ATAC-seq | 4DNFICPNO4M5 | 4DN | https://data.4dnucleome.org/files-processed/4DNFICPNO4M5/ |
| CTCF | ENCFF038RVZ | ENCODE | https://www.encodeproject.org/files/ENCFF038RVZ/ |
| H3K27ac | 4DNFIRN137C9 | 4DN | https://data.4dnucleome.org/files-processed/4DNFIRN137C9/ |
| H3K4me1 | 4DNFIDPEPJ5B | 4DN | https://data.4dnucleome.org/files-processed/4DNFIDPEPJ5B/ |
| H3K4me3 | 4DNFIQP1BBB3 | 4DN | https://data.4dnucleome.org/files-processed/4DNFIQP1BBB3/ |
| **IS (target)** | 4DNFIUK3UVZX | 4DN | https://data.4dnucleome.org/files-processed/4DNFIUK3UVZX/ |
| **RAD21 (model input)** | ENCFF791XXJ | ENCODE (ENCSR000BLD pooled, fold-change, GRCh38) | https://www.encodeproject.org/files/ENCFF791XXJ/ |

> The current six-track configuration uses **ENCFF791XXJ** as the H1-hESC RAD21 track.
>
> Note: an earlier manifest used `4DNFIRPM35DI` as the H1-hESC CTCF track. The 4DN metadata assign
> that file to CTCF in H1-hESC differentiated to definitive endoderm, not to H1-hESC itself, so it
> was removed from the inputs.

### 1.2 GM12878

| Track | Accession | Source | Provider record |
|---|---|---|---|
| ATAC-seq | ENCFF603BJO | ENCODE | https://www.encodeproject.org/files/ENCFF603BJO/ |
| CTCF | ENCFF734CUT | ENCODE | https://www.encodeproject.org/files/ENCFF734CUT/ |
| H3K27ac | ENCFF469WVA | ENCODE | https://www.encodeproject.org/files/ENCFF469WVA/ |
| H3K4me1 | ENCFF564KBE | ENCODE | https://www.encodeproject.org/files/ENCFF564KBE/ |
| H3K4me3 | ENCFF287HAO | ENCODE | https://www.encodeproject.org/files/ENCFF287HAO/ |
| **IS (target)** | 4DNFIUNXO8CU | 4DN | https://data.4dnucleome.org/files-processed/4DNFIUNXO8CU/ |
| **RAD21 (model input)** | ENCFF571ZJJ | ENCODE (bio-rep[1,2] pooled fold-change) | https://www.encodeproject.org/files/ENCFF571ZJJ/ |

### 1.3 IMR-90

| Track | Accession | Source | Provider record |
|---|---|---|---|
| ATAC-seq | ENCFF282RNO | ENCODE | https://www.encodeproject.org/files/ENCFF282RNO/ |
| CTCF | ENCFF105FHL | ENCODE | https://www.encodeproject.org/files/ENCFF105FHL/ |
| H3K27ac | ENCFF699OAR | ENCODE | https://www.encodeproject.org/files/ENCFF699OAR/ |
| H3K4me1 | ENCFF221MJG | ENCODE | https://www.encodeproject.org/files/ENCFF221MJG/ |
| H3K4me3 | ENCFF376ZIM | ENCODE | https://www.encodeproject.org/files/ENCFF376ZIM/ |
| **IS (target)** | 4DNFIZFI8U3R | 4DN | https://data.4dnucleome.org/files-processed/4DNFIZFI8U3R/ |
| **RAD21 (model input)** | ENCFF048PZI | ENCODE (bio-rep[1,2] pooled fold-change) | https://www.encodeproject.org/files/ENCFF048PZI/ |

### 1.4 K562

| Track | Accession | Source | Provider record |
|---|---|---|---|
| ATAC-seq | ENCFF754EAC | ENCODE | https://www.encodeproject.org/files/ENCFF754EAC/ |
| CTCF | ENCFF979PWH | ENCODE | https://www.encodeproject.org/files/ENCFF979PWH/ |
| H3K27ac | ENCFF381NDD | ENCODE | https://www.encodeproject.org/files/ENCFF381NDD/ |
| H3K4me1 | ENCFF607SUJ | ENCODE | https://www.encodeproject.org/files/ENCFF607SUJ/ |
| H3K4me3 | ENCFF253TOF | ENCODE | https://www.encodeproject.org/files/ENCFF253TOF/ |
| **IS (target)** | 4DNFIXU7QLG6 | 4DN | https://data.4dnucleome.org/files-processed/4DNFIXU7QLG6/ |
| **RAD21 (model input)** | ENCFF320RTQ | ENCODE (bio-rep1 fold-change) | https://www.encodeproject.org/files/ENCFF320RTQ/ |

> Note: an earlier manifest used `ENCFF920FUW` as the K562 ATAC-seq track. ENCODE assigns that file
> to `ENCSR859USB`, described as K562 cells stained for GATA1 and sorted for the lowest 15 % of
> expression, so it is not used as the ordinary K562 ATAC-seq input.

---

## 2. Reference genome (hg38)

| File | Purpose | URL |
|---|---|---|
| hg38.fa.gz | GRCh38 reference used to validate chromosome lengths and window bounds through its `.fai` index; sequence-derived model channels are disabled | https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz |

The current pipeline does not consume `hg38.chrom.sizes` or an ENCODE blacklist,
so the download script does not fetch them and no blacklist masking is claimed.

Decompress and index after downloading:

```bash
cd data/raw/reference
gunzip -k hg38.fa.gz
samtools faidx hg38.fa     # writes hg38.fa.fai
export HG38_FA="$(pwd)/hg38.fa"
```

---

## 3. Provenance

- **ENCODE** — every `ENCFF*` accession is from https://www.encodeproject.org/, openly accessible.
- **4D Nucleome Data Portal** — every `4DNFI*` accession is from https://data.4dnucleome.org/,
  openly accessible, no registration required.
- **Target processing** — the four 4DN target records are diamond-insulation bigWigs generated
  with 5-kb source bins and a 100-kb diamond window. The builder averages that signal into
  consecutive 10-kb model targets; `sample_pos` records each 10-kb bin start.
- **Signal semantics** — assay and output-type metadata should be taken from the linked provider
  records; the pipeline consumes their numerical bigWig values without changing accession labels.
- **Assembly** — the 28 core inputs/targets use GRCh38 / hg38. If hg38.fa is already available
  locally, simply `export HG38_FA=/path/to/hg38.fa`.

---

## 4. Hi-C / Micro-C contact matrices (only for the Figure 5 and Figure 7 browser panels)

Training and evaluation in this repository do not need these files, and `download_data.sh` does
not fetch them. They are listed here only to document the contact-map provenance of manuscript
browser panels; figure-assembly assets are distributed separately from this model repository.

| File | Cell line | Accession | Source | Approx. size | Default path |
|---|---|---|---|---|---|
| Hi-C `.mcool` | GM12878 | 4DNFIXVAKX9Q | 4DN | 3.897 GB | `data/raw/hic_4dn/4DNFIXVAKX9Q_GM12878.mcool` |
| Hi-C `.mcool` | IMR-90 | 4DNFIJTOIGOI | 4DN | 8.308 GB | `data/raw/hic_4dn/4DNFIJTOIGOI.mcool` |
| Hi-C `.mcool` | K562 | 4DNFI18UHVRO | 4DN | 7.921 GB | `data/raw/hic_4dn/4DNFI18UHVRO.mcool` |
| Micro-C `.mcool` | GM12878 | GSE225201 (`GSE225201_GM12878_Micro-C.nodups.mapq_20.mcool`) | GEO | 11.158 GB | `data/raw/microc/GSE225201_GM12878_Micro-C.nodups.mapq_20.mcool` |

> The GM12878 Micro-C map (GEO **GSE225201**, hg38, 1 kb) is the resolution control in Figure 5B:
> the same cell type at higher resolution, providing a qualitative check against a purely
> low-resolution or restriction-protocol explanation. It is not independent biology, an
> independent laboratory, or generalisation evidence.

---

## 5. Verification

First check that every expected file exists and is non-empty:

```bash
bash download_data.sh --check
```

Then validate each six-track per-cell configuration:

```bash
for cell in h1hesc gm12878 imr90 k562; do
    python3 scripts/check_data.py \
        --phase-config "configs/inputs_${cell}.yaml" \
        --output "results/logs/check_data_${cell}.json"
done
```

`download_data.sh --check` checks the 28 core bigWigs, compressed/decompressed FASTA and `.fai`
for local presence and non-zero size only. `scripts/check_data.py`
opens the local bigWigs, checks required chromosome names and (in strict mode) chromosome lengths
against the indexed FASTA, and samples windows to check shapes and finite values. The accession
table, ENCODE endpoints and dynamically resolved 4DN URLs document intended provenance, but
neither command compares a portal checksum/MD5 or independently proves that a local file has the
stated accession.
