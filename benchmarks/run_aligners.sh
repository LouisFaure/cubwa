#!/usr/bin/env bash
# Align the same read pairs with bwa 0.7.19 and Parabricks fq2bam --align-only,
# recording time and memory (monitor.py), then compare Parabricks with bwa.
#
# Usage: run_aligners.sh <name> <ref.fa> <R1.fq.gz> <R2.fq.gz> [tools]
#   tools: space-separated subset of "bwa parabricks" (default: both)
# Results go to benchmarks/work/<name>/ and benchmarks/work/results.jsonl.
set -euo pipefail
NAME=$1 REF=$2 R1=$3 R2=$4
TOOLS=${5:-bwa parabricks}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$HERE/..
WORK=$HERE/work/$NAME
mkdir -p "$WORK"
THREADS=${THREADS:-$(nproc)}
K=${K:-10000000}  # fixed batch size: bwa's insert-size statistics are per batch
SIF=${SIF:-/path/to/clara-parabricks_4.8.0-1.sif}
RG='@RG\tID:bench\tSM:bench\tPU:bench\tLB:bench'  # Parabricks requires PU and LB
MON=(uv run --project "$ROOT" --group bench python "$HERE/monitor.py" --out "$HERE/work/results.jsonl")

for tool in $TOOLS; do
    case $tool in
    bwa)
        "${MON[@]}" --name "$NAME/bwa-0.7.19-t$THREADS" --stdout "$WORK/bwa.sam" -- \
            "$ROOT/.ref/bwa/bwa" mem -t "$THREADS" -K "$K" -R "$RG" "$REF" "$R1" "$R2"
        ;;
    parabricks)
        TMP=$WORK/pb_tmp
        mkdir -p "$TMP"
        "${MON[@]}" --name "$NAME/parabricks-4.8.0-fq2bam-align-only" -- \
            apptainer exec --nv -B /path/to/data "$SIF" \
            pbrun fq2bam --ref "$REF" --in-fq "$R1" "$R2" "$RG" --out-bam "$WORK/parabricks.bam" \
            --align-only --num-gpus 1 --bwa-options="-K $K" --tmp-dir "$TMP" --logfile "$WORK/parabricks.log"
        rm -rf "$TMP"
        ;;
    *) echo "unknown tool $tool" >&2; exit 1 ;;
    esac
done

if [[ -f $WORK/bwa.sam && -f $WORK/parabricks.bam ]]; then
    # Parabricks targets bwa 0.7.17, which had no MQ tag (added in 0.7.18)
    uv run --project "$ROOT" python "$HERE/compare_sam.py" "$WORK/bwa.sam" "$WORK/parabricks.bam" --ignore MQ \
        | tee "$WORK/parabricks_vs_bwa.txt"
fi
