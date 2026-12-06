#!/usr/bin/env bash
# Build the benchmark read sets in benchmarks/work/data (git-ignored):
#   atac5M   5M real pairs, 2x50 bp: 10x multiome ATAC (R1 and R3), first reads of lane 1
#            ATAC: the lane's FASTQ prefix, e.g. path/to/sample_S1_L001 (before _R1_001.fastq.gz)
#   wgs5M    5M simulated pairs, 2x150 bp, from GRCh38 with wgsim
#            GENOME: a GRCh38 FASTA
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=$HERE/work/data
mkdir -p "$D"
N=${N:-5000000}

if [[ ! -f $D/atac5M_R2.fq.gz ]]; then
    : "${ATAC:?set ATAC to the FASTQ prefix of a 10x multiome ATAC lane}"
    zcat "${ATAC}_R1_001.fastq.gz" | head -n $((4 * N)) | gzip -1 > "$D/atac5M_R1.fq.gz" &
    zcat "${ATAC}_R3_001.fastq.gz" | head -n $((4 * N)) | gzip -1 > "$D/atac5M_R2.fq.gz" &
    wait
fi

if [[ ! -f $D/wgs5M_R2.fq.gz ]]; then
    : "${GENOME:?set GENOME to a GRCh38 FASTA}"
    # 0.5% base errors, 0.1% mutations of which 15% indels, fragments 400 +- 50 bp
    wgsim -S 11 -N "$N" -1 150 -2 150 -d 400 -s 50 -e 0.005 -r 0.001 -R 0.15 \
        "$GENOME" "$D/wgs5M_R1.fq" "$D/wgs5M_R2.fq" > /dev/null
    gzip -1 "$D/wgs5M_R1.fq" &
    gzip -1 "$D/wgs5M_R2.fq" &
    wait
fi
ls -la "$D"
