#!/usr/bin/env bash
# EpiInsula raw-data download
# Fetches every input bigWig from ENCODE, the Hi-C contact matrices from the 4DN
# Data Portal, and the hg38 reference genome.
#
# Usage:
#   bash scripts/download_data.sh             # download into data/raw/
#   bash scripts/download_data.sh --check     # verify only, download nothing
#   bash scripts/download_data.sh --skip-ref  # skip hg38 (already available locally)
#
# Requires wget (or curl) and samtools (fasta index); ~22 GB of free disk space.
#
# TLS certificates are verified by default.  Set INSECURE_TLS=1 only if your site
# routes HTTPS through an intercepting proxy whose certificate does not validate.

set -euo pipefail

# TLS verification: on by default, disabled only with INSECURE_TLS=1.
if [ "${INSECURE_TLS:-0}" = "1" ]; then
    WGET_TLS_OPT="--no-check-certificate"
    CURL_TLS_OPT="-k"
    echo "WARNING: TLS certificate verification disabled (INSECURE_TLS=1)."
else
    WGET_TLS_OPT=""
    CURL_TLS_OPT=""
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="${PROJECT_ROOT}/data/raw"
REF="${RAW}/reference"

CHECK_ONLY=0
SKIP_REF=0
for arg in "$@"; do
    case "$arg" in
        --check)    CHECK_ONLY=1 ;;
        --skip-ref) SKIP_REF=1 ;;
        -h|--help)
            sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 0 ;;
    esac
done

# ---------- helpers ----------
fetch() {
    # fetch <out_path> <url>
    local out="$1" url="$2"
    if [ -s "$out" ]; then
        echo "  [skip] $(basename "$out") already present"
        return 0
    fi
    if [ "$CHECK_ONLY" -eq 1 ]; then
        echo "  [check] missing: $out  <- $url"
        return 0
    fi
    mkdir -p "$(dirname "$out")"
    echo "  [get]  $(basename "$out")"
    # Downloaded bigWigs are checked afterwards (pyBigWig open + chrom sizes).
    if command -v wget >/dev/null 2>&1; then
        wget -q --show-progress -c ${WGET_TLS_OPT} -O "$out.tmp" "$url" && mv "$out.tmp" "$out"
    else
        curl ${CURL_TLS_OPT} -L --fail -C - -o "$out.tmp" "$url" && mv "$out.tmp" "$out"
    fi
}

ENC()  { echo "https://www.encodeproject.org/files/$1/@@download/$1.bigWig"; }
# 4DN: the /@@download/ path returns 403 here; resolve the public AWS Open Data
# S3 mirror (open_data_url) from the file metadata API instead (retries for robustness).
FDN()  {
    local acc="$1" url=""
    local i
    for i in 1 2 3 4 5; do
        url=$(curl ${CURL_TLS_OPT} -s -m 30 -A "Mozilla/5.0" -H "Accept: application/json" \
            "https://data.4dnucleome.org/files-processed/${acc}/?format=json" 2>/dev/null \
            | python3 -c "import sys,json
try: print(json.load(sys.stdin)['open_data_url'])
except Exception: pass" 2>/dev/null)
        [ -n "$url" ] && break
        sleep 3
    done
    echo "$url"
}

# ---------- H1-hESC ----------
echo "▶ H1-hESC"
fetch "$RAW/H1-hESC/H1-hESC_ATAC-seq_4DNFICPNO4M5.bw" "$(FDN 4DNFICPNO4M5)"
fetch "$RAW/H1-hESC/H1-hESC_CTCF_ENCFF038RVZ.bigWig"  "$(ENC ENCFF038RVZ)"
fetch "$RAW/H1-hESC/H1-hESC_H3K27ac_4DNFIRN137C9.bw"  "$(FDN 4DNFIRN137C9)"
fetch "$RAW/H1-hESC/H1-hESC_H3K4me1_4DNFIDPEPJ5B.bw"  "$(FDN 4DNFIDPEPJ5B)"
fetch "$RAW/H1-hESC/H1-hESC_H3K4me3_4DNFIQP1BBB3.bw"  "$(FDN 4DNFIQP1BBB3)"
fetch "$RAW/H1-hESC/H1-hESC_IS_4DNFIUK3UVZX.bw"       "$(FDN 4DNFIUK3UVZX)"
fetch "$RAW/H1-hESC/cohesin/ENCFF791XXJ.bigWig"       "$(ENC ENCFF791XXJ)"
fetch "$RAW/H1-hESC/cohesin/ENCFF913JGA.bigWig"       "$(ENC ENCFF913JGA)"

# ---------- GM12878 ----------
echo "▶ GM12878"
fetch "$RAW/GM12878/GM12878_ATAC-seq_ENCFF603BJO.bw" "$(ENC ENCFF603BJO)"
fetch "$RAW/GM12878/GM12878_CTCF_ENCFF734CUT.bw"     "$(ENC ENCFF734CUT)"
fetch "$RAW/GM12878/GM12878_H3K27ac_ENCFF469WVA.bw"  "$(ENC ENCFF469WVA)"
fetch "$RAW/GM12878/GM12878_H3K4me1_ENCFF564KBE.bw"  "$(ENC ENCFF564KBE)"
fetch "$RAW/GM12878/GM12878_H3K4me3_ENCFF287HAO.bw"  "$(ENC ENCFF287HAO)"
fetch "$RAW/GM12878/GM12878_IS_4DNFIUNXO8CU.bw"      "$(FDN 4DNFIUNXO8CU)"
fetch "$RAW/GM12878/cohesin/ENCFF571ZJJ.bigWig"      "$(ENC ENCFF571ZJJ)"
fetch "$RAW/GM12878/cohesin/ENCFF235BXX.bigWig"      "$(ENC ENCFF235BXX)"  # SMC3, optional ablation

# ---------- IMR-90 ----------
echo "▶ IMR-90"
fetch "$RAW/IMR-90/IMR-90_ATAC-seq_ENCFF282RNO.bw" "$(ENC ENCFF282RNO)"
fetch "$RAW/IMR-90/IMR-90_CTCF_ENCFF105FHL.bw"     "$(ENC ENCFF105FHL)"
fetch "$RAW/IMR-90/IMR-90_H3K27ac_ENCFF699OAR.bw"  "$(ENC ENCFF699OAR)"
fetch "$RAW/IMR-90/IMR-90_H3K4me1_ENCFF221MJG.bw"  "$(ENC ENCFF221MJG)"
fetch "$RAW/IMR-90/IMR-90_H3K4me3_ENCFF376ZIM.bw"  "$(ENC ENCFF376ZIM)"
fetch "$RAW/IMR-90/IMR-90_IS_4DNFIZFI8U3R.bw"      "$(FDN 4DNFIZFI8U3R)"
fetch "$RAW/IMR-90/cohesin/ENCFF048PZI.bigWig"     "$(ENC ENCFF048PZI)"

# ---------- K562 ----------
echo "▶ K562"
fetch "$RAW/K562/K562_ATAC-seq_ENCFF754EAC.bigWig" "$(ENC ENCFF754EAC)"
fetch "$RAW/K562/K562_CTCF_ENCFF979PWH.bw"     "$(ENC ENCFF979PWH)"
fetch "$RAW/K562/K562_H3K27ac_ENCFF381NDD.bw"  "$(ENC ENCFF381NDD)"
fetch "$RAW/K562/K562_H3K4me1_ENCFF607SUJ.bw"  "$(ENC ENCFF607SUJ)"
fetch "$RAW/K562/K562_H3K4me3_ENCFF253TOF.bw"  "$(ENC ENCFF253TOF)"
fetch "$RAW/K562/K562_IS_4DNFIXU7QLG6.bw"      "$(FDN 4DNFIXU7QLG6)"
fetch "$RAW/K562/cohesin/ENCFF320RTQ.bigWig"   "$(ENC ENCFF320RTQ)"
fetch "$RAW/K562/cohesin/ENCFF652NKM.bigWig"   "$(ENC ENCFF652NKM)"

# ---------- reference genome ----------
if [ "$SKIP_REF" -eq 0 ]; then
    echo "> reference genome hg38"
    fetch "$REF/hg38.fa.gz"            "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"
    fetch "$REF/hg38.chrom.sizes"      "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes"
    fetch "$REF/ENCFF356LFX.bed.gz"    "https://www.encodeproject.org/files/ENCFF356LFX/@@download/ENCFF356LFX.bed.gz"

    if [ "$CHECK_ONLY" -eq 0 ] && [ -s "$REF/hg38.fa.gz" ] && [ ! -s "$REF/hg38.fa" ]; then
        echo "  [unzip] hg38.fa.gz → hg38.fa"
        gunzip -k "$REF/hg38.fa.gz"
    fi
    if [ "$CHECK_ONLY" -eq 0 ] && [ -s "$REF/hg38.fa" ] && [ ! -s "$REF/hg38.fa.fai" ]; then
        if command -v samtools >/dev/null 2>&1; then
            echo "  [index] samtools faidx hg38.fa"
            samtools faidx "$REF/hg38.fa"
        else
            echo "  [warn] samtools not found; run samtools faidx data/raw/reference/hg38.fa manually"
        fi
    fi
    echo ""
    echo "Before training, run:  export HG38_FA=\"$REF/hg38.fa\""
fi

echo ""
echo "Download complete. Next, run  python3 scripts/00_sanity_check.py  to verify integrity."
