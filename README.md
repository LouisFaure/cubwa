# cubwa

Align short reads on the GPU, with the same output as `bwa mem` 0.7.19.

cubwa ports bwa mem stage by stage to CUDA kernels driven from Python
(CuPy), in the style of [cubam](https://github.com/LouisFaure/cubam). Each
stage is checked against bwa itself: `tests/oracle/stages.c` compiles bwa's
`bwamem.c` and prints its intermediate results.

## Status

| Stage | bwa function | Status |
|---|---|---|
| FASTQ batches | `bseq_read` | done, host side |
| Index on the GPU | `bwa_idx_load` | done |
| Seeding: SMEMs, re-seeding, LAST-like seeds | `mem_collect_intv` | done, matches bwa on test data and GRCh38 |
| SA lookup, chaining | `mem_chain` | done, matches bwa on test data and GRCh38 |
| Chain filtering | `mem_chain_flt`, `mem_flt_chained_seeds` | done for reads under ~700 bp (where bwa skips the seed SW), matches bwa |
| Seed extension | `mem_chain2aln`, `ksw_extend2` | done, matches bwa on test data and GRCh38 |
| Dedup, primary, MAPQ | `mem_sort_dedup_patch`, `mem_mark_primary_se` | |
| Pairing, mate rescue | `mem_sam_pe`, `mem_matesw` | |
| CIGAR, SAM/BAM | `mem_reg2aln`, `mem_aln2sam` | |

## Development

```bash
uv sync --extra rapids-cu12
scripts/build_bwa.sh          # bwa 0.7.19 into .ref/bwa
tests/oracle/build.sh         # the stage oracle
scripts/make_test_data.sh     # test reference, reads, bwa alignments
uv run pytest
```

To match bwa, run it with a fixed `-K`: bwa estimates insert sizes per
batch, and without `-K` the batch size depends on the number of threads.

cubwa is GPL-3.0, as it ports code from bwa.
