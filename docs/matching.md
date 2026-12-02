# Matching bwa

cubwa aims at the output of `bwa mem` 0.7.19 exactly, not at alignments
that are as good. Every field and tag of every record should be the same,
`XA` lists, `MQ` and the order of records included.

## How it is tested

**Stage by stage.** `tests/oracle/stages.c` compiles bwa's `bwamem.c`, to
reach its static functions, and prints the intermediate results of bwa:
the SA intervals of seeding, the chains before and after filtering, the
regions before and after dedup, the primary hits and MAPQ, the insert size
statistics of each batch. The tests compare each cubwa stage with them, on
the same reads.

**Whole output.** The tests align simulated reads, single-end and paired, to
a small reference (2.5 Mb of GRCh38 with repeats, and chrM) and compare the
BAM file with the SAM output of bwa. The Smith-Waterman kernels are also tested
against bwa's `ksw.c`, and the warp sorts against its `ks_introsort`.

**GRCh38.** On real 10x ATAC pairs, real 10x gene expression reads and
simulated WGS pairs, `samtools view` of cubwa's BAM file equals the SAM
output of bwa, line for line. `benchmarks/compare_sam.py` compares two files
field by field, for the runs where they differ (Parabricks, for one).

## Not supported yet

- **ALT contigs.** With an `.alt` file next to the index, bwa adds the `pa`
  tag to the reads on ALT contigs; cubwa does not write it yet.
- **Reads of about 700 bp or more.** Chain filtering is exact for reads
  under about 700 bp.
- **Options.** Only bwa's defaults, apart from `-K`, `-R` and `-p`.
- **Input.** FASTQ with 4-line records, as Illumina software and the SRA
  Toolkit write it; no FASTA. With `-p`, every read must have its mate:
  bwa aligns the others as single-end reads, cubwa stops on them.
