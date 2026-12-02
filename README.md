# cubwa

Align short reads on an NVIDIA GPU, with the exact output of `bwa mem` 0.7.19.

cubwa is a stage-by-stage CUDA port of `bwa mem` driven from Python (CuPy). Every stage is checked against an
instrumented `bwa` oracle (`tests/oracle`) so that every alignment, tag (`NM`, `MD`, `MC`, `MQ`, `AS`, `XS`, `RG`,
`SA`, `XA`), and record order matches `bwa mem` 0.7.19 line for line (`samtools view` of its BAM equals `bwa`'s SAM)
— ~35× faster than 6-thread `bwa` and 2.7–5.3× faster end-to-end than NVIDIA Parabricks 4.8 `fq2bam`, with half the
GPU memory and a fraction of the host RAM.

On top of `bwa mem` 0.7.19, cubwa writes BGZF-compressed BAM directly on the GPU (via
[cubam](https://github.com/LouisFaure/cubam)) and adds GPU-native extensions for single-cell and DNA workflows:
sorted 10x scATAC / Multiome `fragments.tsv.gz` and `cellsnp-lite` allele counts straight from raw FASTQs without
writing a BAM (`--fragments`, `--snp-sites`), direct FASTQ/URL streaming, and low-VRAM execution down to ~8.5 GiB via
`--group` without changing alignment output.

## Speed

Measured on GRCh38 (`refdata-cellranger-arc-GRCh38-2024-A`, `-K 10000000`, gzipped FASTQ) with one NVIDIA A100 80 GB,
6 CPU threads, and 96 GiB host RAM:

| Workload (GRCh38) | bwa 0.7.19 (6 thr) | Parabricks 4.8 `fq2bam` | cubwa | Host RAM (Parabricks → cubwa) | GPU RAM (Parabricks → cubwa) |
|---|---:|---:|---:|---:|---:|
| 5M 10x ATAC pairs (2×50 bp) | 340 s | 52.5 s | **9.8 s** | 43.9 → 1.8 GiB | 37.5 → 21.0 GiB |
| 5M simulated WGS pairs (2×150 bp) | ~640 s\* | 51.6 s | **19.0 s** | 28.8 → 1.9 GiB | 37.5 → 18.3 GiB |

cubwa matched 100% of `bwa mem` 0.7.19's records on both sets (10,000,208 ATAC and 10,000,006 WGS records).
Parabricks (`--align-only`) targets `bwa` 0.7.17 (no `MQ` tag) and spends ~25 s before alignment starts; CPU `bwa`
uses ~5.3–5.5 GiB host RAM (`*` CPUs shared with other jobs during the WGS run). cubwa times include loading the
index (0.7 s from page cache) with cached kernels. Full stage breakdowns and history are in
[benchmarks/README.md](benchmarks/README.md) and [docs/benchmarks.md](docs/benchmarks.md).

## Installation

Requires Linux, Python 3.11+, and an NVIDIA GPU with CUDA 12. cubwa uses
[cubam](https://github.com/LouisFaure/cubam) for GPU BGZF/Deflate compression:

```bash
pip install \
    "cubam @ git+https://github.com/LouisFaure/cubam" \
    "cubwa[rapids-cu12] @ git+https://github.com/LouisFaure/cubwa"
```

CuPy compiles and caches the CUDA kernels on the first run (~10 s per 64 bp read-length bucket, in
`~/.cupy/kernel_cache`). See [docs/install.md](docs/install.md) for `uv` and setup details.

## Usage

`cubwa mem` takes `bwa mem`'s positional arguments and writes BAM to `-o`:

```bash
# Paired-end alignment, followed by GPU sort and duplicate marking with cubam
cubwa mem -R '@RG\tID:s1\tSM:s1' GRCh38/genome.fa reads_R1.fq.gz reads_R2.fq.gz -o out.bam
cubam sort out.bam -o sorted.bam
cubam markdup sorted.bam -o marked.bam

# 10x scATAC / Multiome ATAC: raw FASTQs straight to fragments.tsv.gz and cellsnp-lite counts (no BAM written)
cubwa mem GRCh38/genome.fa atac_R1.fq.gz atac_R3.fq.gz \
    --barcode-fastq atac_R2.fq.gz --barcode-whitelist 737K-arc-v1.txt.gz \
    --fragments fragments.tsv.gz --drop-chroms chrM \
    --snp-sites snps.vcf.gz --snp-out pileup/ --snp-min-count 2

# Stream interleaved pairs directly from SRA (no FASTQ on disk)
prefetch SRR123
cubwa mem -p GRCh38/genome.fa <(fasterq-dump --split-spot --stdout SRR123) -o SRR123.bam

# Or stream directly from ENA URLs via ffq
cubwa mem GRCh38/genome.fa -o ERR194147.bam $(ffq --ftp ERR194147 \
    | jq -r '.[] | select(.filename | test("_[12].fastq.gz$")) | .url')
```

- **Indexes:** accepts any unmodified `bwa index` prefix (`.bwt`, `.sa`, `.pac`, `.ann`, `.amb`, optional `.alt`).
- **Inputs:** plain or gzipped 4-line FASTQ (gzip is detected from magic bytes, not the file name) — single-end,
  paired files, interleaved pairs (`-p`), pipes, `-` for stdin, or `http`/`https`/`ftp` URLs, plus an optional
  `--barcode-fastq` (16 bp scATAC or 24 bp Multiome ATAC `R2`, with orientation/offset auto-detection and 1MM
  posterior correction against `--barcode-whitelist`).
- **Outputs:** writes input-order (unsorted) BAM to `-o` (with `bwa mem` 0.7.19's `@HD`/`@SQ`/`@RG` header and tags,
  plus `CB:Z:` when `--barcode-fastq` is given), sorted Cell Ranger-compatible ATAC fragments (`--fragments`,
  BGZF-compressed when ending in `.gz`), and/or `cellsnp-lite` 1.2.3 allele counts (`--snp-sites` + `--snp-out`,
  per-cell with `--barcode-fastq` or single-sample bulk without).

From Python, load the index once on the GPU and align multiple samples without reloading:

```python
from cubwa.index import BwaIndex
from cubwa.mem import mem

index = BwaIndex.load("GRCh38/genome.fa")
for s in ["s1", "s2"]:
    mem(index, f"{s}_R1.fq.gz", f"{s}.bam", r2=f"{s}_R2.fq.gz",
        rg_line=f"@RG\tID:{s}\tSM:{s}")
```

## bwa compatibility & extensions

### bwa mem 0.7.19 baseline
cubwa ports the full `bwa mem` 0.7.19 pipeline — three-pass SMEM seeding (`mem_collect_intv`), SA lookup and `kbtree`
chaining (`mem_chain`), chain filtering (`mem_chain_flt`), banded seed extension (`mem_chain2aln`, `ksw_extend2`),
deduplication and patching (`mem_sort_dedup_patch`), per-batch insert-size estimation (`mem_pestat`), exact 16-lane
striped Smith-Waterman mate rescue (`mem_matesw`, `ksw_align2`), primary/MAPQ/pairing/XA (`mem_mark_primary_se`,
`mem_pair`, `mem_approx_mapq_se`, `mem_gen_alt`), and global CIGAR/NM/MD generation (`mem_reg2aln`, `ksw_global2`) —
preserving `bwa`'s arithmetic, sorts, and tie-breaks.

Because `bwa mem` estimates paired-end insert sizes per batch (`-K`, default 10,000,000 bases here; in `bwa` without
`-K` it scales with the thread count), run `bwa mem` with the same `-K` when comparing outputs. See
[docs/matching.md](docs/matching.md) for oracle testing and details.

### Additions beyond bwa
- **Sorted 10x scATAC / Multiome fragments while aligning (`--barcode-fastq`, `--fragments`):** writes Cell Ranger
  ARC-compatible, Tn5-shifted (+4 / −5 bp), `samtools markdup`-deduplicated `fragments.tsv.gz` directly from raw
  FASTQs without writing or sorting a BAM (ready for `tabix -p bed`). With `--barcode-whitelist`, cubwa auto-detects
  reverse-complement orientation and the 8 bp spacer of 24 bp Multiome ATAC `R2` reads and resolves 1-mismatch
  barcodes globally. See [docs/aligning.md](docs/aligning.md).
- **Per-cell and bulk allele counts while aligning (`--snp-sites`, `--snp-out`):** writes `cellsnp-lite` 1.2.3
  outputs (`cellSNP.base.vcf`, `cellSNP.samples.tsv`, `cellSNP.tag.{AD,DP,OTH}.mtx`) directly during alignment with
  in-place `samtools markdup` deduplication and no BAM written — ready for `vireo`, `numbat`, and similar tools, and
  runnable in the same pass as `--fragments`.
- **Direct BAM output with optional `CB:Z:` tags (`-o`, `--level`):** writes BGZF-compressed BAM directly instead of
  SAM text (omitting the BGZF EOF block on error so `samtools quickcheck` flags truncated files), attaching matched
  `CB:Z:` tags when `--barcode-fastq` is given.
- **GPU memory & streaming controls:** `--group` VRAM scaling without changing `-K` batches, native
  gzip/pipe/`http`/`https`/`ftp` streaming, and resident `BwaIndex.load()` reuse across samples in Python.

### Not supported yet
- **Reads of ~700 bp or more (and `-W`):** `mem_flt_chained_seeds` (`ksw_align2` seed rescoring) is not ported yet;
  chain filtering is exact for reads under ~700 bp.
- **ALT contig `pa:f` tag:** `.alt` files are read (`@SQ ... AH:*` and ALT scoring/XA limits), but `pa:f` is not
  emitted yet.
- **Other `bwa mem` options:** runs with `bwa mem`'s default scoring and thresholds; apart from `-K`, `-R`, and `-p`,
  other `bwa mem` flags are not exposed yet.
- **FASTA, multi-line FASTQ, and mixed `-p` streams:** strict 4-line FASTQ only; with `-p`, every read must have its
  mate (unpaired reads among pairs raise an error instead of falling back to single-end).

## GPU memory

The compacted index stays on the GPU (**3.6 GiB** for GRCh38, vs 5.1 GiB in `bwa`'s 64-bit layout). `--group` sets
how many bases the GPU aligns at once (100 Mb by default) without changing alignment output. Smaller groups fit
smaller GPUs (measured on 5M GRCh38 pairs):

| `--group` | Peak GPU memory (ATAC / WGS) | Runtime vs 100 Mb (ATAC / WGS) |
|---:|---:|---:|
| `100000000` (default) | 21.0 / 18.3 GiB | baseline |
| `30000000` | 11.3 / 10.9 GiB | +12% / +35% |
| `10000000` | 8.7 / 8.4 GiB | +41% / +130% |

A 12 GB GPU runs GRCh38 at `--group 30000000`, and a 10 GB GPU at `--group 10000000`.

## Documentation & development

Guides and references live in `docs/`: [installation](docs/install.md), [aligning & SRA streaming](docs/aligning.md),
[command line](docs/cli.md), [Python API](docs/api.md), [GPU pipeline](docs/pipeline.md),
[matching bwa](docs/matching.md), and [benchmarks](docs/benchmarks.md).

```bash
uv sync --extra rapids-cu12
scripts/build_bwa.sh          # bwa 0.7.19 into .ref/bwa
tests/oracle/build.sh         # the stage oracle
scripts/make_test_data.sh     # test reference, reads, bwa alignments
uv run pytest
```

cubwa is GPL-3.0, as it ports code from `bwa` (see [LICENSE](LICENSE)). GPU Deflate uses
[cubam](https://github.com/LouisFaure/cubam), and the CRC-32 combine helpers in `bamout.py` follow zlib.
