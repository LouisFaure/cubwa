#!/usr/bin/env bash
# Align the 1M-pair subsets and compare the records with a reference BAM of each (default: cubwa_a086f92.bam,
# the output of an earlier cubwa checked against bwa), byte for byte.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REF=${REF:-/path/to/refdata-cellranger-arc-GRCh38-2024-A/fasta/genome.fa}
WANT=${WANT:-cubwa_a086f92.bam}
for s in ${SETS:-wgs atac}; do
    W=$HERE/work/${s}1M
    t=$(date +%s.%N)
    uv run --project "$HERE/.." cubwa mem -R '@RG\tID:bench\tSM:bench\tPU:bench\tLB:bench' "$REF" \
        "$HERE/work/data/${s}1M_R1.fq.gz" "$HERE/work/data/${s}1M_R2.fq.gz" -o "$W/cubwa.bam"
    dt=$(echo "$(date +%s.%N) - $t" | bc)
    if cmp -s <(samtools view "$W/cubwa.bam") <(samtools view "$W/$WANT"); then
        echo "$s: identical to $WANT ($dt s)"
    else
        echo "$s: DIFFERS from $WANT ($dt s)"
        exit 1
    fi
done
