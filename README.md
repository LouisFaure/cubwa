# cubwa

Align short reads on the GPU, with the same output as `bwa mem` 0.7.19.

cubwa ports bwa mem stage by stage to CUDA kernels driven from Python
(CuPy), in the style of [cubam](https://github.com/LouisFaure/cubam). Each
stage is checked against bwa itself: `tests/oracle/stages.c` compiles bwa's
`bwamem.c` and prints its intermediate results.

## Usage

```bash
cubwa mem -R '@RG\tID:s1\tSM:s1' ref.fa reads_R1.fq.gz reads_R2.fq.gz -o out.bam
```

`ref.fa` is a prefix of an index built by `bwa index`. The BAM holds the
records of `bwa mem` 0.7.19 in input order (unsorted, as bwa writes them):
`samtools view` of it equals bwa's SAM line for line. Run bwa with the same
`-K` (default here 10,000,000) to compare: bwa estimates insert sizes per batch.

From Python, `cubwa.mem.mem(index, r1, out, r2=...)`.

## Status

| Stage | bwa function | Status |
|---|---|---|
| FASTQ batches | `bseq_read` | done (plain gzip, host inflate, GPU parsing) |
| Index on the GPU | `bwa_idx_load` | done |
| Seeding | `mem_collect_intv` | done |
| SA lookup, chaining | `mem_chain` | done |
| Chain filtering | `mem_chain_flt`, `mem_flt_chained_seeds` | done for reads under ~700 bp |
| Seed extension | `mem_chain2aln`, `ksw_extend2` | done |
| Dedup, patching | `mem_sort_dedup_patch` | done |
| Primary hits, MAPQ, XA | `mem_mark_primary_se`, `mem_approx_mapq_se`, `mem_gen_alt` | done |
| Insert sizes, mate rescue, pairing | `mem_pestat`, `mem_matesw` (`ksw_align2`), `mem_pair`, `mem_sam_pe` | done |
| CIGAR, NM, MD, records | `mem_reg2aln` (`ksw_global2`), `mem_aln2sam` | done, written as BAM (BGZF by cubam) |

Each stage is tested against bwa itself (`tests/oracle`), and the whole
output against `bwa mem` on test data and on GRCh38 (real 10x ATAC pairs,
real GEX reads, simulated WGS pairs): identical. Not done yet: ALT contigs
(`pa:f` tag), reads of ~700 bp or more, options other than the defaults
(`-K`, `-R` and `-p` aside), FASTA input.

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
