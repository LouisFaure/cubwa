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

| Set | Group | Index load | FASTQ | Seeding | Peak GPU memory |
|---|---:|---:|---:|---:|---:|
| `atac5M` | 100 Mb | 5.0 s | 1.1 s | 1.8 s | 10.2 GiB |
| `wgs5M` | 100 Mb | 4.9 s | 2.1 s | 10.6 s | 7.5 GiB |
| `wgs5M` | 300 Mb | 4.9 s | 2.2 s | 8.9 s | 11.8 GiB |

The index takes 5.0 GiB of GPU memory.

Seeding (`mem_collect_intv`) per read, against bwa on one thread
(`tests/oracle/stages`, 500k reads of R1):

| Set | bwa, 1 thread | cubwa |
|---|---:|---:|
| `atac5M` | 25.5 µs | 0.18 µs |
| `wgs5M` | 77.6 µs | 1.06 µs |

The second seeding pass (re-seeding inside long SMEMs) takes most of the WGS
time: almost every simulated 150 bp read has a full-length exact match.
