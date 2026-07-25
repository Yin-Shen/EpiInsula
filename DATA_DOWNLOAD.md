# EpiInsula — data download manifest

> Every raw bigWig comes from a public repository (ENCODE and the 4D Nucleome Data Portal).
> Listed below are the exact accessions and download URLs for all input tracks, the target
> insulation score (IS) and the reference genome, for all four cell lines.
>
> One-shot download: `bash scripts/download_data.sh` (fetches every bigWig plus hg38 and checks
> the file sizes).
>
> Volume: about **22 GB** for training and evaluation (4 cell lines × ~5 GB epigenomic +
> ~1.3 GB cohesin + 3.3 GB hg38 + a few kB of blacklist). The genome-browser panels of Figures 5
> and 7 need a further **~23 GB** of Hi-C / Micro-C contact matrices; see section 4.
>
> **The model reads six tracks per cell line**: ATAC-seq, CTCF, H3K4me1, H3K4me3, H3K27ac and
> RAD21 (one RAD21 track per cell line). The second RAD21 track and SMC3 listed below were inputs
> to an early cohesin ablation and are optional; the released model does not use them.

---

## 0. Directory layout

The download must produce exactly this layout, otherwise the configs will not find the files:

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
│       ├── ENCFF791XXJ.bigWig             # RAD21 (ENCSR000BLD pooled) — model input
│       └── ENCFF913JGA.bigWig             # RAD21_B (ENCSR000ECE pooled) — optional
├── GM12878/
│   ├── GM12878_ATAC-seq_ENCFF603BJO.bw
│   ├── GM12878_CTCF_ENCFF734CUT.bw
│   ├── GM12878_H3K27ac_ENCFF469WVA.bw
│   ├── GM12878_H3K4me1_ENCFF564KBE.bw
│   ├── GM12878_H3K4me3_ENCFF287HAO.bw
│   ├── GM12878_IS_4DNFIUNXO8CU.bw
│   └── cohesin/
│       ├── ENCFF571ZJJ.bigWig             # RAD21, bio-rep[1,2] pooled — model input
│       └── ENCFF235BXX.bigWig             # SMC3 — optional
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
        ├── ENCFF320RTQ.bigWig             # RAD21 (bio-rep1) — model input
        └── ENCFF652NKM.bigWig             # RAD21_B (bio-rep2) — optional

data/raw/reference/
├── hg38.fa                                 # ~3.3 GB uncompressed; a .fai index is required
└── ENCFF356LFX.bed.gz                      # ENCODE blacklist v2 (hg38)
```

---

## 1. Input tracks (five epigenomic marks + RAD21 + the target IS, per cell line)

### 1.1 H1-hESC

| Track | Accession | Source | URL |
|---|---|---|---|
| ATAC-seq | 4DNFICPNO4M5 | 4DN | https://data.4dnucleome.org/files-processed/4DNFICPNO4M5/@@download/4DNFICPNO4M5.bw |
| CTCF | ENCFF038RVZ | ENCODE | https://www.encodeproject.org/files/ENCFF038RVZ/@@download/ENCFF038RVZ.bigWig |
| H3K27ac | 4DNFIRN137C9 | 4DN | https://data.4dnucleome.org/files-processed/4DNFIRN137C9/@@download/4DNFIRN137C9.bw |
| H3K4me1 | 4DNFIDPEPJ5B | 4DN | https://data.4dnucleome.org/files-processed/4DNFIDPEPJ5B/@@download/4DNFIDPEPJ5B.bw |
| H3K4me3 | 4DNFIQP1BBB3 | 4DN | https://data.4dnucleome.org/files-processed/4DNFIQP1BBB3/@@download/4DNFIQP1BBB3.bw |
| **IS (target)** | 4DNFIUK3UVZX | 4DN | https://data.4dnucleome.org/files-processed/4DNFIUK3UVZX/@@download/4DNFIUK3UVZX.bw |
| **RAD21 (model input)** | ENCFF791XXJ | ENCODE (ENCSR000BLD pooled, fold-change, GRCh38) | https://www.encodeproject.org/files/ENCFF791XXJ/@@download/ENCFF791XXJ.bigWig |
| RAD21_B (optional, ablation) | ENCFF913JGA | ENCODE (ENCSR000ECE pooled, fold-change, GRCh38) | https://www.encodeproject.org/files/ENCFF913JGA/@@download/ENCFF913JGA.bigWig |

> The released model uses **ENCFF791XXJ** as the H1-hESC RAD21 track; ENCFF913JGA belongs to the
> optional early two-channel cohesin ablation. ENCODE has no SMC3 ChIP-seq for H1-hESC.
>
> Note: an earlier manifest used `4DNFIRPM35DI` as the H1-hESC CTCF track. The 4DN metadata assign
> that file to CTCF in H1-hESC differentiated to definitive endoderm, not to H1-hESC itself, so it
> was removed from the inputs.

### 1.2 GM12878

| Track | Accession | Source | URL |
|---|---|---|---|
| ATAC-seq | ENCFF603BJO | ENCODE | https://www.encodeproject.org/files/ENCFF603BJO/@@download/ENCFF603BJO.bigWig |
| CTCF | ENCFF734CUT | ENCODE | https://www.encodeproject.org/files/ENCFF734CUT/@@download/ENCFF734CUT.bigWig |
| H3K27ac | ENCFF469WVA | ENCODE | https://www.encodeproject.org/files/ENCFF469WVA/@@download/ENCFF469WVA.bigWig |
| H3K4me1 | ENCFF564KBE | ENCODE | https://www.encodeproject.org/files/ENCFF564KBE/@@download/ENCFF564KBE.bigWig |
| H3K4me3 | ENCFF287HAO | ENCODE | https://www.encodeproject.org/files/ENCFF287HAO/@@download/ENCFF287HAO.bigWig |
| **IS (target)** | 4DNFIUNXO8CU | 4DN | https://data.4dnucleome.org/files-processed/4DNFIUNXO8CU/@@download/4DNFIUNXO8CU.bw |
| **RAD21 (model input)** | ENCFF571ZJJ | ENCODE (bio-rep[1,2] pooled fold-change) | https://www.encodeproject.org/files/ENCFF571ZJJ/@@download/ENCFF571ZJJ.bigWig |
| SMC3 (optional, ablation) | ENCFF235BXX | ENCODE | https://www.encodeproject.org/files/ENCFF235BXX/@@download/ENCFF235BXX.bigWig |

### 1.3 IMR-90

| Track | Accession | Source | URL |
|---|---|---|---|
| ATAC-seq | ENCFF282RNO | ENCODE | https://www.encodeproject.org/files/ENCFF282RNO/@@download/ENCFF282RNO.bigWig |
| CTCF | ENCFF105FHL | ENCODE | https://www.encodeproject.org/files/ENCFF105FHL/@@download/ENCFF105FHL.bigWig |
| H3K27ac | ENCFF699OAR | ENCODE | https://www.encodeproject.org/files/ENCFF699OAR/@@download/ENCFF699OAR.bigWig |
| H3K4me1 | ENCFF221MJG | ENCODE | https://www.encodeproject.org/files/ENCFF221MJG/@@download/ENCFF221MJG.bigWig |
| H3K4me3 | ENCFF376ZIM | ENCODE | https://www.encodeproject.org/files/ENCFF376ZIM/@@download/ENCFF376ZIM.bigWig |
| **IS (target)** | 4DNFIZFI8U3R | 4DN | https://data.4dnucleome.org/files-processed/4DNFIZFI8U3R/@@download/4DNFIZFI8U3R.bw |
| **RAD21 (model input)** | ENCFF048PZI | ENCODE (bio-rep[1,2] pooled fold-change) | https://www.encodeproject.org/files/ENCFF048PZI/@@download/ENCFF048PZI.bigWig |

### 1.4 K562

| Track | Accession | Source | URL |
|---|---|---|---|
| ATAC-seq | ENCFF754EAC | ENCODE | https://www.encodeproject.org/files/ENCFF754EAC/@@download/ENCFF754EAC.bigWig |
| CTCF | ENCFF979PWH | ENCODE | https://www.encodeproject.org/files/ENCFF979PWH/@@download/ENCFF979PWH.bigWig |
| H3K27ac | ENCFF381NDD | ENCODE | https://www.encodeproject.org/files/ENCFF381NDD/@@download/ENCFF381NDD.bigWig |
| H3K4me1 | ENCFF607SUJ | ENCODE | https://www.encodeproject.org/files/ENCFF607SUJ/@@download/ENCFF607SUJ.bigWig |
| H3K4me3 | ENCFF253TOF | ENCODE | https://www.encodeproject.org/files/ENCFF253TOF/@@download/ENCFF253TOF.bigWig |
| **IS (target)** | 4DNFIXU7QLG6 | 4DN | https://data.4dnucleome.org/files-processed/4DNFIXU7QLG6/@@download/4DNFIXU7QLG6.bw |
| **RAD21 (model input)** | ENCFF320RTQ | ENCODE (bio-rep1 fold-change) | https://www.encodeproject.org/files/ENCFF320RTQ/@@download/ENCFF320RTQ.bigWig |
| RAD21_B (optional, ablation) | ENCFF652NKM | ENCODE (bio-rep2 fold-change) | https://www.encodeproject.org/files/ENCFF652NKM/@@download/ENCFF652NKM.bigWig |

> Note: an earlier manifest used `ENCFF920FUW` as the K562 ATAC-seq track. ENCODE assigns that file
> to `ENCSR859USB`, described as K562 cells stained for GATA1 and sorted for the lowest 15 % of
> expression, so it is not used as the ordinary K562 ATAC-seq input.

---

## 2. Reference genome (hg38)

| File | Purpose | URL |
|---|---|---|
| hg38.fa.gz | DNA sequence source for the one-hot encoder; GRCh38 primary assembly | https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz |
| hg38.chrom.sizes | Chromosome lengths, used by pyBigWig | https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes |
| ENCFF356LFX.bed.gz | ENCODE blacklist v2 (hg38); masks low-quality signal regions | https://www.encodeproject.org/files/ENCFF356LFX/@@download/ENCFF356LFX.bed.gz |

Decompress and index after downloading:

```bash
cd data/raw/reference
gunzip hg38.fa.gz
samtools faidx hg38.fa     # writes hg38.fa.fai
export HG38_FA="$(pwd)/hg38.fa"
```

---

## 3. Provenance

- **ENCODE** — every `ENCFF*` accession is from https://www.encodeproject.org/, openly accessible.
- **4D Nucleome Data Portal** — every `4DNFI*` accession is from https://data.4dnucleome.org/,
  openly accessible, no registration required.
- **bigWig type** — the epigenomic tracks are fold-change-over-control bigWigs; the IS track is the
  insulation score computed from Hi-C on a 10 kb grid.
- **Assembly** — GRCh38 / hg38 throughout, matching the target IS. If hg38.fa is already available
  locally, simply `export HG38_FA=/path/to/hg38.fa`.

---

## 4. Hi-C / Micro-C contact matrices (only for the Figure 5 and Figure 7 browser panels)

Training and evaluation do not need these files. They are read only by
`fig5_panelA_browser.py`, `fig5_panelB_browser.py`, `fig7_col3a1_browser.py` and `fig7_compose.py`,
and `download_data.sh` does not fetch them by default. The rendered browser panels ship with the
code package, so the figures rebuild without these matrices.

| File | Cell line | Accession | Source | Approx. size | Default path |
|---|---|---|---|---|---|
| Hi-C `.mcool` | GM12878 | 4DNFIXVAKX9Q | 4DN | 3.7 GB | `data/raw/hic_4dn/4DNFIXVAKX9Q_GM12878.mcool` |
| Hi-C `.mcool` | IMR-90 | 4DNFIJTOIGOI | 4DN | 7.8 GB | `data/raw/hic_4dn/4DNFIJTOIGOI.mcool` |
| Hi-C `.mcool` | K562 | 4DNFI18UHVRO | 4DN | several GB | `data/raw/hic_4dn/4DNFI18UHVRO.mcool` |
| Micro-C `.mcool` | GM12878 | GSE225201 | GEO | 11.2 GB | `data/raw/microc/GM12878_microc.mcool` |

These paths can be overridden with `EPIINSULA_HIC_IMR90`, `EPIINSULA_HIC_K562` and
`EPIINSULA_MICROC_GM12878`.

> The GM12878 Micro-C map (GEO **GSE225201**, hg38, 1 kb) is the resolution control in Figure 5B:
> the same cell type at higher resolution, which rules out a low-resolution or restriction-protocol
> artefact. It is not independent biology, an independent laboratory, or generalisation evidence.

---

## 5. Verification

After downloading, run:

```bash
python3 scripts/00_sanity_check.py
```

It fails immediately if a bigWig is missing or if the chromosome naming is wrong (for example `1`
instead of `chr1`).
