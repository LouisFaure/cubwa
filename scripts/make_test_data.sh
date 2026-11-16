#!/usr/bin/env bash
# Build the small test reference, its bwa index, simulated reads, and the
# reference alignments from CPU bwa, into tests/data/generated (git-ignored).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
GENOME=${GENOME:-/path/to/refdata-cellranger-arc-GRCh38-2024-A/fasta/genome.fa}
OUT=$ROOT/tests/data/generated
BWA=$ROOT/.ref/bwa/bwa
mkdir -p "$OUT"
cd "$OUT"

# 2.5 Mb over three contigs: two chromosome slices with repeats, and chrM
samtools faidx "$GENOME" chr22:20000001-22000000 chr21:30000001-30500000 chrM \
    | sed 's/^>chr22:.*/>chr22s/; s/^>chr21:.*/>chr21s/' > ref.fa
"$BWA" index ref.fa 2> index.log

uv run --project "$ROOT" python "$ROOT/tests/simulate.py" ref.fa sim -n 20000 -s 1

# Fixed -K: bwa estimates insert sizes per batch, so batches must not depend on threads
"$BWA" mem -K 10000000 -t 6 ref.fa sim_R1.fq.gz sim_R2.fq.gz > bwa_pe.sam 2> bwa_pe.log
"$BWA" mem -K 10000000 -t 6 ref.fa sim_R1.fq.gz > bwa_se.sam 2> bwa_se.log

# Interleaved pairs, as fasterq-dump --split-spot writes them, for -p (bwa's smart pairing)
paste <(zcat sim_R1.fq.gz | paste - - - -) <(zcat sim_R2.fq.gz | paste - - - -) | tr '\t' '\n' | gzip > sim_interleaved.fq.gz
"$BWA" mem -K 10000000 -t 6 -p ref.fa sim_interleaved.fq.gz > bwa_p.sam 2> bwa_p.log
ls -la "$OUT"
