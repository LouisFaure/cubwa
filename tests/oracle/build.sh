#!/usr/bin/env bash
# Build the stage oracle against the reference bwa in .ref/bwa.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BWA=$HERE/../../.ref/bwa
OBJS=$(for o in utils kthread kstring ksw bwt bntseq bwa bwamem_pair bwamem_extra malloc_wrap \
       QSufSort bwt_gen rope rle is bwtindex; do echo "$BWA/$o.o"; done)
/usr/bin/gcc -O2 -std=gnu99 -w -DHAVE_PTHREAD -DUSE_MALLOC_WRAPPERS -I"$BWA" \
    "$HERE/stages.c" $OBJS -o "$HERE/stages" -lz -lm -lpthread -lrt
# bwa's ksw.c as a shared library, for unit tests of the Smith-Waterman ports
/usr/bin/gcc -O2 -shared -fPIC -w -I"$BWA" "$BWA/ksw.c" "$BWA/malloc_wrap.c" -DUSE_MALLOC_WRAPPERS -o "$HERE/libksw.so"
