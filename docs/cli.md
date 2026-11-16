# Command line

```bash
cubwa mem -R '@RG\tID:s1\tSM:s1' GRCh38/genome.fa \
    reads_R1.fq.gz reads_R2.fq.gz -o out.bam
```

`cubwa mem` takes the arguments of `bwa mem` in the same order: the index
prefix, then one FASTQ file for single-end reads or two for pairs. The BAM
file goes to `-o` rather than to standard output. See {doc}`aligning` for
the output, and for why `-K` matters when comparing with bwa.

`cubwa mem --help` lists the options, and works on a machine without a GPU.

## Options

```{eval-rst}
.. argparse::
   :module: cubwa.cli
   :func: build_parser
   :prog: cubwa
   :path: mem
   :nodescription:
   :nodefault:
```
