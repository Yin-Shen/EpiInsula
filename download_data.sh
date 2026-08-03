#!/usr/bin/env bash
# EpiInsula raw-data download
# Fetches the six model-input tracks and target bigWig for each cell line from
# ENCODE and the 4D Nucleome Data Portal, plus the hg38 FASTA. Hi-C/Micro-C
# matrices and legacy ablation tracks are not downloaded.
#
# Usage:
#   bash download_data.sh             # download into data/raw/
#   bash download_data.sh --check     # check expected files; download nothing
#   bash download_data.sh --skip-ref  # skip hg38 (already available locally)
#
# Requires curl, python3 and gunzip; wget is used for downloads when available.
# samtools is needed to index the FASTA. Allow at least 30 GB for the raw files;
# building the processed HDF5 files requires substantially more space.
#
# TLS certificates are verified by default.  Set INSECURE_TLS=1 only if your site
# routes HTTPS through an intercepting proxy whose certificate does not validate.

set -euo pipefail

# TLS verification: on by default, disabled only with INSECURE_TLS=1.
if [ "${INSECURE_TLS:-0}" = "1" ]; then
    WGET_TLS_OPTS=(--no-check-certificate)
    CURL_TLS_OPTS=(-k)
    echo "WARNING: TLS certificate verification disabled (INSECURE_TLS=1)."
else
    WGET_TLS_OPTS=()
    CURL_TLS_OPTS=()
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW="${PROJECT_ROOT}/data/raw"
REF="${RAW}/reference"

CHECK_ONLY=0
SKIP_REF=0
MISSING_COUNT=0
for arg in "$@"; do
    case "$arg" in
        --check)    CHECK_ONLY=1 ;;
        --skip-ref) SKIP_REF=1 ;;
        -h|--help)
            sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 2 ;;
    esac
done

if [ "$CHECK_ONLY" -eq 0 ]; then
    REQUIRED_COMMANDS=(curl python3)
    if [ "$SKIP_REF" -eq 0 ]; then
        REQUIRED_COMMANDS+=(gunzip)
    fi
    for command_name in "${REQUIRED_COMMANDS[@]}"; do
        if ! command -v "$command_name" >/dev/null 2>&1; then
            echo "Required command not found: $command_name" >&2
            exit 2
        fi
    done
fi

# ---------- helpers ----------
fetch() {
    # fetch <out_path> <url>
    local out="$1" url="$2"
    if [ -z "$url" ]; then
        echo "Resolved download URL is empty for $out" >&2
        return 1
    fi
    if [ -s "$out" ]; then
        echo "  [skip] $(basename "$out") already present"
        return 0
    fi
    if [ "$CHECK_ONLY" -eq 1 ]; then
        echo "  [check] missing: $out  <- $url"
        MISSING_COUNT=$((MISSING_COUNT + 1))
        return 0
    fi
    mkdir -p "$(dirname "$out")"
    echo "  [get]  $(basename "$out")"
    # Downloaded bigWigs are checked afterwards (pyBigWig open + chrom sizes).
    if command -v wget >/dev/null 2>&1; then
        wget -q --show-progress -c "${WGET_TLS_OPTS[@]}" -O "$out.tmp" "$url" && mv "$out.tmp" "$out"
    else
        curl "${CURL_TLS_OPTS[@]}" -L --fail -C - -o "$out.tmp" "$url" && mv "$out.tmp" "$out"
    fi
}

ENC()  { echo "https://www.encodeproject.org/files/$1/@@download/$1.bigWig"; }
# 4DN: the /@@download/ path returns 403 here; resolve the public AWS Open Data
# S3 mirror (open_data_url) from the file metadata API instead (retries for robustness).
FDN()  {
    local acc="$1" url=""
    local _
    for _ in 1 2 3 4 5; do
        url=$(curl "${CURL_TLS_OPTS[@]}" -s -m 30 -A "Mozilla/5.0" -H "Accept: application/json" \
            "https://data.4dnucleome.org/files-processed/${acc}/?format=json" 2>/dev/null \
            | python3 -c "import sys,json
try: print(json.load(sys.stdin)['open_data_url'])
except Exception: pass" 2>/dev/null)
        [ -n "$url" ] && break
        sleep 3
    done
    if [ -z "$url" ]; then
        echo "Could not resolve public open_data_url for ${acc}" >&2
        return 1
    fi
    echo "$url"
}

fetch_4dn() {
    local out="$1" acc="$2"
    if [ -s "$out" ]; then
        fetch "$out" "4DN accession ${acc}"
        return
    fi
    if [ "$CHECK_ONLY" -eq 1 ]; then
        fetch "$out" "4DN accession ${acc} (resolved at download time)"
        return
    fi
    local url
    url="$(FDN "$acc")"
    fetch "$out" "$url"
}

check_local() {
    local path="$1"
    if [ ! -s "$path" ]; then
        echo "  [check] missing: $path"
        MISSING_COUNT=$((MISSING_COUNT + 1))
    fi
}

# ---------- H1-hESC ----------
echo "▶ H1-hESC"
fetch_4dn "$RAW/H1-hESC/H1-hESC_ATAC-seq_4DNFICPNO4M5.bw" "4DNFICPNO4M5"
fetch "$RAW/H1-hESC/H1-hESC_CTCF_ENCFF038RVZ.bigWig"  "$(ENC ENCFF038RVZ)"
fetch_4dn "$RAW/H1-hESC/H1-hESC_H3K27ac_4DNFIRN137C9.bw" "4DNFIRN137C9"
fetch_4dn "$RAW/H1-hESC/H1-hESC_H3K4me1_4DNFIDPEPJ5B.bw" "4DNFIDPEPJ5B"
fetch_4dn "$RAW/H1-hESC/H1-hESC_H3K4me3_4DNFIQP1BBB3.bw" "4DNFIQP1BBB3"
fetch_4dn "$RAW/H1-hESC/H1-hESC_IS_4DNFIUK3UVZX.bw" "4DNFIUK3UVZX"
fetch "$RAW/H1-hESC/cohesin/ENCFF791XXJ.bigWig"       "$(ENC ENCFF791XXJ)"

# ---------- GM12878 ----------
echo "▶ GM12878"
fetch "$RAW/GM12878/GM12878_ATAC-seq_ENCFF603BJO.bw" "$(ENC ENCFF603BJO)"
fetch "$RAW/GM12878/GM12878_CTCF_ENCFF734CUT.bw"     "$(ENC ENCFF734CUT)"
fetch "$RAW/GM12878/GM12878_H3K27ac_ENCFF469WVA.bw"  "$(ENC ENCFF469WVA)"
fetch "$RAW/GM12878/GM12878_H3K4me1_ENCFF564KBE.bw"  "$(ENC ENCFF564KBE)"
fetch "$RAW/GM12878/GM12878_H3K4me3_ENCFF287HAO.bw"  "$(ENC ENCFF287HAO)"
fetch_4dn "$RAW/GM12878/GM12878_IS_4DNFIUNXO8CU.bw" "4DNFIUNXO8CU"
fetch "$RAW/GM12878/cohesin/ENCFF571ZJJ.bigWig"      "$(ENC ENCFF571ZJJ)"

# ---------- IMR-90 ----------
echo "▶ IMR-90"
fetch "$RAW/IMR-90/IMR-90_ATAC-seq_ENCFF282RNO.bw" "$(ENC ENCFF282RNO)"
fetch "$RAW/IMR-90/IMR-90_CTCF_ENCFF105FHL.bw"     "$(ENC ENCFF105FHL)"
fetch "$RAW/IMR-90/IMR-90_H3K27ac_ENCFF699OAR.bw"  "$(ENC ENCFF699OAR)"
fetch "$RAW/IMR-90/IMR-90_H3K4me1_ENCFF221MJG.bw"  "$(ENC ENCFF221MJG)"
fetch "$RAW/IMR-90/IMR-90_H3K4me3_ENCFF376ZIM.bw"  "$(ENC ENCFF376ZIM)"
fetch_4dn "$RAW/IMR-90/IMR-90_IS_4DNFIZFI8U3R.bw" "4DNFIZFI8U3R"
fetch "$RAW/IMR-90/cohesin/ENCFF048PZI.bigWig"     "$(ENC ENCFF048PZI)"

# ---------- K562 ----------
echo "▶ K562"
fetch "$RAW/K562/K562_ATAC-seq_ENCFF754EAC.bigWig" "$(ENC ENCFF754EAC)"
fetch "$RAW/K562/K562_CTCF_ENCFF979PWH.bw"     "$(ENC ENCFF979PWH)"
fetch "$RAW/K562/K562_H3K27ac_ENCFF381NDD.bw"  "$(ENC ENCFF381NDD)"
fetch "$RAW/K562/K562_H3K4me1_ENCFF607SUJ.bw"  "$(ENC ENCFF607SUJ)"
fetch "$RAW/K562/K562_H3K4me3_ENCFF253TOF.bw"  "$(ENC ENCFF253TOF)"
fetch_4dn "$RAW/K562/K562_IS_4DNFIXU7QLG6.bw" "4DNFIXU7QLG6"
fetch "$RAW/K562/cohesin/ENCFF320RTQ.bigWig"   "$(ENC ENCFF320RTQ)"

# ---------- reference genome ----------
if [ "$SKIP_REF" -eq 0 ]; then
    echo "> reference genome hg38"
    fetch "$REF/hg38.fa.gz"            "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"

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
    if [ "$CHECK_ONLY" -eq 0 ]; then
        echo ""
        echo "Before training, run:  export HG38_FA=\"$REF/hg38.fa\""
    else
        check_local "$REF/hg38.fa"
        check_local "$REF/hg38.fa.fai"
    fi
fi

echo ""
if [ "$CHECK_ONLY" -eq 1 ]; then
    if [ "$MISSING_COUNT" -gt 0 ]; then
        echo "File-presence check failed: ${MISSING_COUNT} expected file(s) are missing or empty."
        exit 1
    fi
    echo "File-presence check passed. This does not validate portal checksums or accession identity."
else
    echo "Download step complete. Next, run python3 scripts/check_data.py with each per-cell phase config."
fi
