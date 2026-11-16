# Aligning reads

::::{tab-set}
:sync-group: interface

:::{tab-item} Shell
:sync: shell

```bash
# pairs
cubwa mem -R '@RG\tID:s1\tSM:s1' GRCh38/genome.fa \
    reads_R1.fq.gz reads_R2.fq.gz -o out.bam

# single-end reads
cubwa mem GRCh38/genome.fa reads.fq.gz -o out.bam
```

See {doc}`cli` for the options.
:::

:::{tab-item} Python
:sync: python

```python
from cubwa.index import BwaIndex
from cubwa.mem import mem

# Load the index once, for several samples
index = BwaIndex.load("GRCh38/genome.fa")
for s in ["s1", "s2"]:
    mem(index, f"{s}_R1.fq.gz", f"{s}.bam", r2=f"{s}_R2.fq.gz",
        rg_line=f"@RG\tID:{s}\tSM:{s}")
```

See {doc}`api` for the parameters.
:::

::::

The first argument is the prefix of a bwa index (see {doc}`install`). The
reads are FASTQ, gzipped or not: files, pipes, or standard input (`-`).
With two files, the reads of the second are the mates of those of the
first, in the same order. With `-p`, as with bwa, one file holds the pairs,
each read followed by its mate with the same name.

## Reads from SRA

cubwa reads FASTQ from pipes, so a run can be aligned while it downloads,
with no FASTQ on disk.

[ffq](https://github.com/pachterlab/ffq) finds the FASTQ files of a run on
ENA, which `curl` then streams:

```bash
ffq --ftp ERR194147 | jq -r '.[] | select(.filetype == "fastq") | .url'
# .../ERR194147.fastq.gz    reads without a mate, if any
# .../ERR194147_1.fastq.gz
# .../ERR194147_2.fastq.gz

ENA=ftp://ftp.sra.ebi.ac.uk/vol1/fastq/ERR194/ERR194147
cubwa mem GRCh38/genome.fa \
    <(curl -s $ENA/ERR194147_1.fastq.gz) \
    <(curl -s $ENA/ERR194147_2.fastq.gz) -o ERR194147.bam
```

The SRA Toolkit streams the pairs of a run interleaved, for `-p`:

```bash
cubwa mem -p GRCh38/genome.fa \
    <(fastq-dump --split-spot --stdout ERR194147) -o ERR194147.bam
```

or writes them to two files first:

```bash
fasterq-dump --split-3 ERR194147 -O fq/
cubwa mem GRCh38/genome.fa fq/ERR194147_1.fastq fq/ERR194147_2.fastq \
    -o ERR194147.bam
```

With `-p`, bwa aligns a read without a mate as single-end. cubwa does not
yet, and stops at the first such read: every read must have its mate.

## Output

The BAM file holds the records that `bwa mem` writes, in the same order:
input order, not sorted. [cubam](https://cubam.readthedocs.io) sorts it
and marks duplicates on the GPU, using the `MC` tags that cubwa writes:

```bash
cubam sort out.bam -o sorted.bam
cubam markdup sorted.bam -o marked.bam
```

The header has the `@SQ` lines of the index, the `@RG` line given by `-R`,
and a `@PG` line with the cubwa command. With `-R`, every record gets the
`RG` tag of the read group, as bwa does it.

`--level` sets the compression level of the BAM file (default 2). The BAM
blocks are compressed on the GPU, by cubam, while the next reads are
aligned.

## Batches and insert sizes

bwa reads its input in batches of `-K` bases and estimates the insert size
distribution of the pairs separately in each batch. The batches therefore
change the output, and cubwa keeps them: its `-K` is bwa's, with the same
default of 10,000,000 bases.

Without `-K`, bwa makes its batches 10,000,000 bases times the number of
threads. To compare cubwa with bwa, run bwa with `-K 10000000` (or the
same `-K` on both).

`--group` (100 Mb by default) is how many bases the GPU aligns at once. It
covers several bwa batches and changes the speed and the memory, not the
output (see [GPU memory](install.md#gpu-memory)).

## Options

cubwa runs bwa mem with its default scoring and thresholds. Apart from `-K`
and `-R`, bwa's options are not available yet. See {doc}`matching` for what
else is not supported.
