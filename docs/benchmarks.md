# Benchmarks

Two sets of 5 million read pairs, aligned to GRCh38
(`refdata-cellranger-arc-GRCh38-2024-A` of 10x):

- **ATAC**: 2x50 bp, R1 and R3 of one lane of a 10x multiome ATAC library
- **WGS**: 2x150 bp, simulated with `wgsim` from GRCh38 (0.5% errors,
  fragments of 400 ± 50 bp)

All runs on one NVIDIA A100 80 GB, 6 CPU threads and 96 GiB of host memory,
with `-K 10000000` and gzipped FASTQ input. cubwa is at commit ee97d2b.

## Speed and memory

| Reads | Aligner | Wall | Host memory | GPU memory |
|---|---|---:|---:|---:|
| ATAC | bwa 0.7.19, 6 threads | 340 s | 5.5 GiB | |
| ATAC | Parabricks 4.8.0 `fq2bam --align-only` | 52.5 s | 43.9 GiB | 37.5 GiB |
| ATAC | cubwa | 9.83 s | 1.8 GiB | 21.0 GiB |
| WGS | bwa 0.7.19, 6 threads | ~640 s\* | 5.3 GiB | |
| WGS | Parabricks 4.8.0 `fq2bam --align-only` | 51.6 s | 28.8 GiB | 37.5 GiB |
| WGS | cubwa | 19.0 s | 1.9 GiB | 18.3 GiB |

\*Other jobs shared the CPUs during this run.

Host memory is the peak RSS of the whole process tree, and GPU memory the
peak device memory in use. cubwa's times include loading the index (0.7 s
from the page cache) and assume compiled kernels: a first run compiles them,
about 10 s per range of read lengths. About 25 s of each Parabricks run
come before alignment starts.

## Output

| Reads | Aligner | Records identical to bwa 0.7.19 |
|---|---|---|
| ATAC | cubwa | 100% of 10,000,208 |
| ATAC | Parabricks | 100% of 10,000,208, without `MQ` |
| WGS | cubwa | 100% of 10,000,006 |
| WGS | Parabricks | 100% of 10,000,006, without `MQ` |

Parabricks follows bwa 0.7.17, which has no `MQ` tag (mate mapping quality,
added in 0.7.18). 0.7.17 to 0.7.19 give the same alignments otherwise.

## Smaller GPUs

Peak GPU memory and time with smaller groups (`--group`), against 100 Mb
groups (measured at commit 57ea230):

| `--group` | ATAC: time, peak | WGS: time, peak |
|---:|---:|---:|
| 30 Mb | +12%, 11.3 GiB | +35%, 10.9 GiB |
| 10 Mb | +41%, 8.7 GiB | +130%, 8.4 GiB |

The scripts are in `benchmarks/` (see {doc}`development`).
