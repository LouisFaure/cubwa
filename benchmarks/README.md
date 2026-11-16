# Benchmarks

cubwa must give the same alignments as `bwa mem` 0.7.19, faster than
Parabricks `fq2bam` and with less memory.

All runs: one NVIDIA A100 80 GB, 6 CPU threads, 96 GiB host memory (SLURM
allocation), GRCh38 (10x `refdata-cellranger-arc-GRCh38-2024-A`), `-K 10000000`.
Inputs are plain gzip FASTQ.

## Read sets

`make_bench_data.sh` builds them in `work/data`.

| Set | Reads | Source |
|---|---|---|
| `atac5M` | 5M pairs, 2x50 bp | 10x multiome ATAC, R1 and R3 of lane 1 |
| `wgs5M` | 5M pairs, 2x150 bp | `wgsim` from GRCh38, 0.5% errors, fragments 400 ± 50 bp |

## Whole aligners

`run_aligners.sh <set> <ref> <R1> <R2>`. Host memory is the peak RSS of the
whole process tree; GPU memory the peak device memory in use.

| Set | Aligner | Wall | Host memory | GPU memory | Same as bwa 0.7.19 |
|---|---|---:|---:|---:|---|
| `atac5M` | bwa 0.7.19, 6 threads | 340 s | 5.5 GiB | | |
| `atac5M` | Parabricks 4.8.0 `fq2bam --align-only` | 52.5 s | 43.9 GiB | 37.5 GiB | 100% of 10,000,208 records, without `MQ` |
| `wgs5M` | bwa 0.7.19, 6 threads | ~640 s\* | 5.3 GiB | | |
| `wgs5M` | Parabricks 4.8.0 `fq2bam --align-only` | 51.6 s | 28.8 GiB | 37.5 GiB | 100% of 10,000,006 records, without `MQ` |
| `atac5M` | cubwa (d61d888) | 113.8 s | 12.1 GiB | 43.8 GiB | 100% of 10,000,208 records |
| `wgs5M` | cubwa (d61d888) | 124.5 s | 12.1 GiB | 34.0 GiB | 100% of 10,000,006 records |
| `atac5M` | cubwa (46f6665) | 21.9 s | 1.5 GiB | 26.2 GiB | 100% of 10,000,208 records |
| `wgs5M` | cubwa (46f6665) | 37.8 s | 1.5 GiB | 22.1 GiB | 100% of 10,000,006 records |
| `atac5M` | cubwa (9ae366a) | 20.2 s | 1.5 GiB | 26.1 GiB | 100% of 10,000,208 records |
| `wgs5M` | cubwa (9ae366a) | 31.8 s | 1.5 GiB | 20.9 GiB | 100% of 10,000,006 records |
| `atac5M` | cubwa (7d5eaa3) | 16.2 s | 1.5 GiB | 26.1 GiB | 100% of 10,000,208 records |
| `wgs5M` | cubwa (7d5eaa3) | 29.4 s | 1.5 GiB | 21.9 GiB | 100% of 10,000,006 records |
| `atac5M` | cubwa (8448689) | 9.95 s | 1.9 GiB | 21.0 GiB | 100% of 10,000,208 records |
| `wgs5M` | cubwa (8448689) | 21.6 s | 1.9 GiB | 18.5 GiB | 100% of 10,000,006 records |
| `atac5M` | cubwa (f710d4f) | 9.83 s | 1.8 GiB | 21.0 GiB | 100% of 10,000,208 records |
| `wgs5M` | cubwa (f710d4f) | 19.0 s | 1.9 GiB | 18.3 GiB | 100% of 10,000,006 records |

cubwa (f710d4f) is 5.3x faster than Parabricks on `atac5M` and 2.7x on
`wgs5M`, with half its GPU memory and far less host memory. Wall times include loading
the index (0.7 s, from the page cache) and assume the kernels are already
compiled: a first run builds them, about 10 s per read-length bucket.

What changed since d61d888: mate rescue runs its Smith-Waterman as a batch of
jobs, one thread each, and replays the rest of `mem_matesw` per pair (13.6 s
to 1.7 s per 1M WGS pairs); the CIGAR global alignments run one warp per job
(8x); repetitive reads are seeded one warp per read; the index is streamed to
the GPU; buffers are sized from what each step needs and freed early (see
`PERFORMANCE_REVIEW.md` for the memory analysis).

On 1M WGS pairs the GPU time (5.9 s) splits into extension (26%), seeding
(24%), the rescue Smith-Waterman (14%), pairing (6%), SA lookup (5%) and the
rest below 4% each.

What changed from 46f6665 to 9ae366a: in seed extension, the per-seed
bookkeeping (seed order, containment tests, seed coverage) runs across the warp
instead of on one lane, and each DP row runs in one pass. In seeding, the second
pass (re-seeding inside long SMEMs) runs as separate jobs, one warp each, and
the interval lists of the first pass take 16 bytes instead of 32. Per 667k WGS
reads, extension went from 0.40 to 0.32 s and seeding from 0.47 to 0.20 s; on
2M ATAC reads, from 0.54 to 0.28 s and from 0.29 to 0.18 s. On 1M WGS pairs
(stages synchronised one by one) the longest steps are now mate rescue and
pairing (1.6 s), extension (1.2 s), seeding and chaining (0.6 s each).

From 9ae366a to 7d5eaa3, mate rescue and pairing: the sorts that bwa runs on
long hit lists (the rescue dedup, mark primary, mem_pair) run as parallel rank
sorts when the keys are distinct, which is when any sort gives bwa's order;
pairs with 128+ hits run the planning and pairing kernels one warp per pair;
the striped Smith-Waterman emulation drops redundant saturations. Per group
(2M ATAC reads / 667k WGS reads) this step went from 1.89 to 0.87 s and from
0.375 to 0.25 s. The rescue Smith-Waterman is now most of what remains (0.30
and 0.19 s), three quarters of it in the lazy-F loop that exactness requires.

From 7d5eaa3 to 8448689:
- Host work overlaps the GPU. Each FASTQ file is inflated by a process of
  its own into page-locked shared memory, starting while the index loads; a
  thread inflating in the main process lost the GIL to the kernel launches,
  and the GPU waited for reads about 0.9 s per 1M WGS pairs. The BAM is
  compressed on a stream of its own by a writer thread while the next group
  aligns, with a warp per block for the CRC32 and page-locked copies to the
  host.
- Dedup after extension runs a warp per read past 4 regions (ATAC 0.44 to
  0.055 s per group).
- The SA walk keeps each BWT block in registers, and the chain B-tree keeps
  key positions in its nodes (chaining per WGS group 0.171 to 0.105 s).
- Mate rescue: `ks_introsort`, and the comb sort it turns to on sorted input,
  run on the warp to the same arrangement (`tests/test_sort.py`), so lists
  with tied ends no longer re-sort on one lane after every hit. Long lists
  use bitonic sorts, the incremental dedup and the list upkeep take fewer
  passes, and `sw_u8_jobs` runs 32 threads per block under 168 registers.
- Pairing: `mark_primary`, the records and `mem_pair`'s sort run across the
  warp, and pairs with 8+ hits take a warp each.
- Extension: rows past 32 columns run a version compiled for their columns
  per lane (WGS 0.315 to 0.273 s per group).
- The memory pool releases its free blocks before pe_jobs, the peak, once per
  group.

Per group, pe_jobs went from 0.87 to 0.55 s on ATAC and from 0.25 to 0.20 s on
WGS.

From 8448689 to f710d4f: the lazy-F loop of the rescue Smith-Waterman runs in
closed form. That loop only lowers f and raises H to it, so H ends as the max
of H and the f entering its lane, less e_ins per segment; the f entering each
lane is a scan over the 16 lanes. One pass with no branch replaces up to 16
with a test after each segment, for the same H (WGS 168 to 61 ms per group,
pe_jobs 0.20 to 0.10 s; ATAC, 4 segments, 244 to 224 ms). In extension, the
contig clip uses the chain's contig and the seeds of a chain sort by shuffles
or a bitonic network (ATAC 0.283 to 0.273 s per group).

\*Other jobs shared the CPUs during this run.

Parabricks targets bwa 0.7.17 (`toolversion.py` in the image). bwa 0.7.18
added the `MQ` tag (mate mapping quality); 0.7.17 to 0.7.19 give the same
alignments otherwise. Parabricks writes BAM, bwa writes SAM. About 25 s of
each Parabricks run come before alignment starts (index loading).

## cubwa stages

`bench_stages.py` times the stages ported so far, after loading the index and
compiling the kernels. The GPU runs groups of bwa batches (`--group` bases)
at once; the bwa batches stay marked for the insert-size statistics.
"FASTQ" is the reading time not hidden behind the GPU work (host inflate in a
thread, parsing on the GPU). GPU memory is the peak of the CuPy pool, index
included.

| Set | Index load | FASTQ | Seeding | Chaining | Filtering | Extension | Peak GPU memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| `atac5M` | 5.0 s | 1.1 s | 1.6 s | 1.2 s | 0.42 s | 3.3 s | 23.8 GiB |
| `wgs5M` | 5.0 s | 2.0 s | 9.5 s | 3.0 s | 0.55 s | 10.1 s | 15.9 GiB |

Groups of 100 Mb. The index (BWT, SA, packed reference) takes 5.0 GiB of GPU
memory. Chaining and filtering keep scratch room per hit and per chain, most
of the peak: to be cut down.

Extension runs one warp per read. Within a row of `ksw_extend2`, the
deletion and insertion scores come from the diagonal score only, so a row
is a max-plus prefix scan across the lanes; the band, row maximum, Z-drop
and early stops are warp votes on the same values as in `ksw.c`. With one
thread per read it took 45.8 s on `wgs5M` (5.6 G cells/s).

Filtering runs one warp per read: some reads have over 1,000 chains, and the
pairwise overlap test of `mem_chain_flt` is quadratic in them. With one
thread per read it took 4.4 s (ATAC) and 6.1 s (WGS).

Per read, against bwa on one thread (`tests/oracle/stages`, 500k reads of
R1; bwa's chaining is its `mem_chain` time minus seeding):

| Set | Stage | bwa, 1 thread | cubwa |
|---|---|---:|---:|
| `atac5M` | seeding | 25–31 µs | 0.16 µs |
| `atac5M` | chaining | 54 µs | 0.12 µs |
| `wgs5M` | seeding | 78–98 µs | 0.95 µs |
| `wgs5M` | chaining | 118 µs | 0.30 µs |

bwa's times vary with the other jobs on the node.

The second seeding pass (re-seeding inside long SMEMs) takes most of the WGS
time: almost every simulated 150 bp read has a full-length exact match.
