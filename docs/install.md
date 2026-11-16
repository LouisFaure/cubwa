# Installation

cubwa needs Linux, Python 3.11 or newer, and an NVIDIA GPU with CUDA 12.
The GPU libraries come with the `rapids-cu12` extra: CuPy and the nvCOMP C
library. cubwa writes its BAM output with
[cubam](https://github.com/LouisFaure/cubam), which installs with it:

```bash
pip install \
    "cubam @ git+https://github.com/LouisFaure/cubam" \
    "cubwa[rapids-cu12] @ git+https://github.com/LouisFaure/cubwa"
```

or with uv:

```bash
uv pip install \
    "cubam @ git+https://github.com/LouisFaure/cubam" \
    "cubwa[rapids-cu12] @ git+https://github.com/LouisFaure/cubwa"
```

## The index

cubwa reads the index that `bwa index` builds (`.bwt`, `.sa`, `.pac`,
`.ann`, `.amb`) and takes its prefix, as bwa does. An index built for bwa
works as it is:

```bash
bwa index GRCh38/genome.fa
```

The index is loaded on the GPU at the start of each run. For GRCh38 it takes
3.6 GiB of GPU memory (5.1 GiB in bwa's layout: cubwa stores the occurrence
counts and suffix array values on 32 bits for references up to 4 Gbp).

## GPU memory

cubwa aligns 100 Mb of reads at a time on the GPU (`--group`). On 5 million
read pairs of GRCh38 this peaks at 21 GiB (ATAC) and 18 GiB (WGS), index
included. Smaller groups need less memory and run slower:

| `--group` | Peak GPU memory | Time, ATAC / WGS |
|---:|---:|---:|
| 100 Mb | 18–21 GiB | |
| 30 Mb | 11 GiB | +12% / +35% |
| 10 Mb | 8.5 GiB | +41% / +130% |

The group size does not change the output: bwa's batches (`-K`) stay marked
inside a group.

## First run

CuPy compiles the kernels on the first run, about 10 s for each range of
read lengths (64 bp each), and keeps them in its cache (`~/.cupy/kernel_cache`) for later
runs.
