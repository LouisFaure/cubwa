# cubwa: bwa mem on the GPU

cubwa aligns short reads on an NVIDIA GPU and writes the same records as
`bwa mem` 0.7.19: `samtools view` of its BAM file equals bwa's SAM output
line for line. It ports bwa mem stage by stage to CUDA kernels driven from
Python (CuPy), and checks each stage against bwa itself.

```bash
cubwa mem -R '@RG\tID:s1\tSM:s1' GRCh38/genome.fa \
    reads_R1.fq.gz reads_R2.fq.gz -o out.bam
```

On 5 million read pairs of GRCh38, on one A100:

| Reads | bwa mem, 6 threads | Parabricks `fq2bam` | cubwa |
|---|---:|---:|---:|
| 10x ATAC, 2x50 bp | 340 s | 52.5 s | 9.8 s |
| Simulated WGS, 2x150 bp | ~640 s | 51.6 s | 19.0 s |

cubwa's output was identical to bwa's on all 10 million records of each
set. See [Benchmarks](benchmarks.md) for memory and details.

::::{grid} 1 1 2 2
:gutter: 2

:::{grid-item-card} {fas}`download` Installation
:link: install
:link-type: doc
:shadow: none

Requirements, the bwa index, and GPU memory.
:::

:::{grid-item-card} {fas}`play` Aligning reads
:link: aligning
:link-type: doc
:shadow: none

Paired or single-end reads, read groups, batches and output order.
:::

:::{grid-item-card} {fas}`diagram-project` Pipeline
:link: pipeline
:link-type: doc
:shadow: none

Each stage of bwa mem, and how it runs on the GPU.
:::

:::{grid-item-card} {fas}`equals` Matching bwa
:link: matching
:link-type: doc
:shadow: none

How the output is tested against bwa, and what is not supported yet.
:::

::::

```{toctree}
:hidden:
:caption: Guide

install
aligning
```

```{toctree}
:hidden:
:caption: How it works

pipeline
matching
```

```{toctree}
:hidden:
:caption: Reference

cli
api
benchmarks
development
```
