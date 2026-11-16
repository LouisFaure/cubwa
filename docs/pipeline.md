# Pipeline

cubwa runs the stages of `bwa mem` in bwa's order, each as GPU kernels over
a group of reads (100 Mb by default) instead of one read at a time per
thread. Each stage keeps bwa's arithmetic and bwa's order of operations,
including its sorts and tie-breaks, so that it gives the same result.

| Stage | bwa function | cubwa module |
|---|---|---|
| Reading FASTQ | `bseq_read` | `cubwa.fastq` |
| Loading the index | `bwa_idx_load` | `cubwa.index` |
| Seeding | `mem_collect_intv` | `cubwa.seeds` |
| SA lookup, chaining | `mem_chain` | `cubwa.chain` |
| Chain filtering | `mem_chain_flt`, `mem_flt_chained_seeds` | `cubwa.chain` |
| Seed extension | `mem_chain2aln`, `ksw_extend2` | `cubwa.extend` |
| Dedup, patching | `mem_sort_dedup_patch` | `cubwa.finalize` |
| Insert sizes | `mem_pestat` | `cubwa.pe` |
| Mate rescue | `mem_matesw`, `ksw_align2` | `cubwa.pe`, `cubwa._sw` |
| Primary hits, pairing, MAPQ, XA | `mem_mark_primary_se`, `mem_pair`, `mem_approx_mapq_se`, `mem_gen_alt` | `cubwa.pe`, `cubwa.output` |
| CIGAR, NM, MD | `mem_reg2aln`, `ksw_global2` | `cubwa.output` |
| Records | `mem_aln2sam` | `cubwa.output`, `cubwa.bamout` |

## Reading

A process of its own inflates each FASTQ file (ISA-L) ahead of the GPU,
into page-locked shared memory, starting while the index loads. The GPU
splits the records and encodes the bases as bwa does. Batches are cut where
`bseq_read` cuts them, and a group of reads keeps its bwa batches apart for
the insert sizes.

## Index

The index files of `bwa index` are streamed to the GPU. The FM index keeps
bwa's layout, so that the search walks the same words as bwa, but the
occurrence counts and suffix array values take 32 bits instead of 64 (3.6
GiB for GRCh38 instead of 5.1 GiB).

## Seeding and chaining

Seeding finds the SA intervals of the exact matches of each read, with the
three passes of bwa: maximal exact matches, re-seeding inside long ones,
and the LAST-like pass. Repetitive reads, and the re-seeding jobs, take a
warp each. The SA walk keeps each BWT block in registers.

Chaining looks up the hits of each interval as bwa visits them, then builds
the chains of each read with bwa's B-tree, so that chains at the same
position come out in bwa's order. Filtering runs a warp per read: some reads
have over 1,000 chains, and the overlap test of `mem_chain_flt` is quadratic
in them.

## Extension

Extension runs a warp per read, in bwa's order: chains in order, the seeds
of a chain by score, each seed skipped when an earlier region already covers
it. Within a row of `ksw_extend2`, the deletion and insertion scores depend
on the diagonal score only, so a row is a max-plus prefix scan across the
lanes of the warp. The band, the row maximum, Z-drop and early stops are warp
votes on the same values as in `ksw.c`.

## Pairs

Insert sizes are estimated per bwa batch. Mate rescue aligns a mate to a
window around each hit of the other read with `ksw_align2`, whose result
depends on the SSE2 layout of bwa's striped Smith-Waterman: each GPU thread
replays its 16 byte lanes exactly, and the lazy-F loop runs in closed form.
The sorts that bwa runs on hit lists run on the warp to the same order.
Pairs with many hits take a warp each.

## Records

Each record, and each entry of an `XA` tag, is a job: its CIGAR, NM and MD
come from bwa's global alignment, one warp per job. The records are written
as BAM bytes on the GPU, and compressed by cubam's nvCOMP code on a CUDA
stream of their own while the next group aligns.
