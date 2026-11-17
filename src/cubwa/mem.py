"""``bwa mem`` on the GPU: reads to BAM, stage by stage."""

from __future__ import annotations

from pathlib import Path

from .bamout import BamWriter
from .chain import chain_reads, filter_chains
from .extend import extend_chains
from .fastq import read_groups
from .finalize import dedup_regions, from_extension
from .index import BwaIndex
from .options import MemOptions
from .output import bam_header, bam_records, reg2aln, sam_header, se_jobs
from .pe import pe_jobs, pestat
from .seeds import collect_intervals


def align_regions(index: BwaIndex, batch, opt: MemOptions):
    """mem_align1_core for every read of a batch: its regions, deduplicated."""
    iv = collect_intervals(index, batch.codes, batch.offsets, batch.lengths, opt)
    ch = chain_reads(index, iv, batch.lengths, opt)
    del iv
    ch = filter_chains(ch, batch.lengths, opt)
    rg = extend_chains(index, batch.codes, batch.offsets, batch.lengths, ch, opt)
    del ch
    rr = from_extension(rg)
    del rg
    return dedup_regions(index, batch.codes, batch.offsets, batch.lengths, rr, opt)


def mem(
    index: str | Path | BwaIndex,
    r1: str | Path,
    out: str | Path,
    r2: str | Path | None = None,
    opt: MemOptions | None = None,
    rg_line: str | None = None,
    pg_line: str | None = None,
    group_bases: int = 100_000_000,
    level: int = 2,
    interleaved: bool = False,
) -> None:
    """Align reads (paired when r2 is given, or interleaved) and write a BAM file, with the records of bwa mem.

    Parameters
    ----------
    index
        Prefix of an index built by ``bwa index``, or an index already loaded with
        :meth:`BwaIndex.load <cubwa.index.BwaIndex.load>`, to align several samples without loading it again.
    r1
        FASTQ file of the reads, or of read 1 (gzipped or not). A pipe works too, ``"-"`` reads standard
        input, and an http, https or ftp URL is downloaded as it is read.
    out
        BAM file to write. The records are those of ``bwa mem`` 0.7.19, in input order.
    r2
        FASTQ file of read 2, for pairs.
    opt
        Options of bwa mem. Only ``chunk_size`` (``-K``) may differ from bwa's defaults.
    rg_line
        Read group header line, as bwa's ``-R`` (``@RG\\tID:foo\\tSM:bar``). Every record gets its ``RG`` tag.
    pg_line
        ``@PG`` header line.
    group_bases
        Bases aligned at once on the GPU. Smaller groups take less GPU memory; the output is the same.
    level
        Compression level of the BGZF blocks.
    interleaved
        ``r1`` holds pairs, mates side by side with the same name, as bwa's ``-p`` takes them. Every read must
        have its mate: single reads among the pairs are not supported yet.
    """
    import cupy as cp

    opt = opt or MemOptions()
    pool = cp.get_default_memory_pool()
    if interleaved and r2 is not None:
        raise ValueError("interleaved pairs come in one file: give r2 or interleaved, not both")
    paired = r2 is not None or interleaved
    # inflating from now on
    groups = read_groups(r1, r2, chunk_size=opt.chunk_size, group_bases=group_bases, interleaved=interleaved)
    if not isinstance(index, BwaIndex):
        index = BwaIndex.load(index)
    with BamWriter(out, level=level) as w:
        w.write(bam_header(index, sam_header(index, rg_line, pg_line)))
        for b in groups:
            rr = align_regions(index, b, opt)
            # release the blocks the pool keeps from the stages so far (of all sizes) before pe_jobs, the peak:
            # it then takes fresh blocks of its own sizes, and the GPU memory in use stays near its needs
            pool.free_all_blocks()
            if not paired:
                jb = se_jobs(rr, b.first_id, opt)
            else:
                pes, pair_batch = pestat(index, rr, b.bwa_batches, opt)
                jb = pe_jobs(index, b, rr, pes, pair_batch, opt)
            del rr
            al = reg2aln(index, b.codes, b.offsets, b.lengths, jb, opt)
            out = bam_records(index, b, jb, al, rg_line, paired=paired)
            del jb, al, b
            w.write(out)  # compressed and written while the next group is aligned
            del out
