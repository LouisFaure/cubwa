"""``bwa mem`` on the GPU: reads to BAM, ATAC fragments, and ``cellsnp-lite`` allele counts."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path

from .alleles import AlleleCollector, AlleleStats
from .bamout import BamWriter
from .barcodes import BarcodeMatcher
from .chain import chain_reads, filter_chains
from .extend import extend_chains
from .fastq import read_groups
from .finalize import dedup_regions, from_extension
from .fragments import FragmentCollector, FragmentStats
from .index import BwaIndex
from .options import MemOptions
from .output import bam_header, bam_records, reg2aln, sam_header, se_jobs
from .pe import pe_jobs, pestat
from .seeds import collect_intervals


def _rg_sample(rg_line: str | None) -> str:
    if not rg_line:
        return "sample"
    for field in rg_line.replace("\\t", "\t").split("\t"):
        if field.startswith("SM:") and len(field) > 3:
            return field[3:]
    for field in rg_line.replace("\\t", "\t").split("\t"):
        if field.startswith("ID:") and len(field) > 3:
            return field[3:]
    return "sample"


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
    out: str | Path | None = None,
    r2: str | Path | None = None,
    opt: MemOptions | None = None,
    rg_line: str | None = None,
    pg_line: str | None = None,
    group_bases: int = 100_000_000,
    level: int = 2,
    interleaved: bool = False,
    *,
    barcode_fastq: str | Path | None = None,
    barcode_whitelist: str | Path | None = None,
    barcode_rc: bool | None = None,
    barcode_offset: int | None = None,
    barcode_suffix: str = "",
    fragments: str | Path | None = None,
    frag_min_mapq: int = 31,
    frag_shift: tuple[int, int] = (4, -5),
    frag_max_dist: int | None = 5000,
    frag_proper_pair: bool = False,
    frag_require_representative: bool = True,
    frag_min_length: int = 1,
    keep_chroms: Sequence[str] | None = None,
    drop_chroms: Sequence[str] = (),
    snp_sites: str | Path | None = None,
    snp_out: str | Path | None = None,
    snp_barcodes: str | Path | list[str] | None = None,
    snp_min_mapq: int = 20,
    snp_min_len: int = 30,
    snp_min_count: int = 20,
    snp_min_maf: float = 0.0,
    snp_no_orphan: bool = True,
    snp_dedup: bool = True,
) -> FragmentStats | AlleleStats | tuple[FragmentStats, AlleleStats] | None:
    """Align reads (paired when r2 is given, or interleaved) and write BAM, ATAC fragments, and/or allele counts.

    Parameters
    ----------
    index
        Prefix of an index built by ``bwa index``, or an index already loaded with
        :meth:`BwaIndex.load <cubwa.index.BwaIndex.load>`, to align several samples without loading it again.
    r1
        FASTQ file of the reads, or of read 1 (gzipped or not). A pipe works too, ``"-"`` reads standard
        input, and an http, https or ftp URL is downloaded as it is read.
    out
        BAM file to write, or ``None`` when only ``fragments`` and/or ``snp_out`` is requested. The records are
        those of ``bwa mem`` 0.7.19, in input order (plus ``CB:Z:`` tags when ``barcode_fastq`` is given).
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
        Compression level of the BGZF blocks (BAM and ``.gz`` fragments).
    interleaved
        ``r1`` holds pairs, mates side by side with the same name, as bwa's ``-p`` takes them. Every read must
        have its mate: single reads among the pairs are not supported yet.
    barcode_fastq
        FASTQ of cell barcodes (e.g. 10x scATAC R2), one read per pair (or per read in single-end mode).
    barcode_whitelist
        Optional whitelist (plain or gzipped, one barcode per line) for 1-mismatch correction and orientation
        auto-detection.
    barcode_rc
        Reverse-complement barcode reads (``None`` auto-detects against ``barcode_whitelist``, or forward without one).
    barcode_offset
        0-based start position of the barcode within each barcode read (``None`` auto-detects 0 vs right-aligned
        for 24 bp 10x Multiome R2 reads).
    barcode_suffix
        Optional suffix appended to barcodes in output (e.g. ``"-1"``).
    fragments
        Output path for sorted Cell Ranger-compatible ATAC fragments (``chrom, start, end, barcode, count``),
        BGZF-compressed when ending in ``.gz``. Requires paired reads and ``barcode_fastq``.
    frag_min_mapq, frag_shift, frag_max_dist, frag_proper_pair, frag_require_representative, frag_min_length
        Fragment calling rules (defaults match Cell Ranger ARC 2.0.2 / ``cubam fragments``).
    keep_chroms, drop_chroms
        Contig include/exclude lists for fragment calling.
    snp_sites, snp_out
        VCF of known SNP sites (plain or gzipped) and output directory for ``cellsnp-lite`` 1.2.3 files
        (``cellSNP.base.vcf``, ``cellSNP.samples.tsv``, ``cellSNP.tag.{AD,DP,OTH}.mtx``). Per-cell when
        ``barcode_fastq`` is given, single-sample bulk otherwise.
    snp_barcodes
        Optional list/file of cell barcodes for allele counting, in output column order. Without it, every
        barcode with a counted hit at a site is emitted in sorted order.
    snp_min_mapq, snp_min_len, snp_min_count, snp_min_maf, snp_no_orphan, snp_dedup
        ``cellsnp-lite`` read/site filters and ``samtools markdup`` duplicate exclusion (default ``True``).

    Returns
    -------
    ``FragmentStats`` when only ``fragments`` is requested, ``AlleleStats`` when only ``snp_out`` is requested,
    ``(FragmentStats, AlleleStats)`` when both are requested, or ``None`` for BAM-only runs.
    """
    import cupy as cp

    opt = opt or MemOptions()
    want_snp = snp_sites is not None or snp_out is not None
    if want_snp and (snp_sites is None or snp_out is None):
        raise ValueError("snp_sites (--snp-sites) and snp_out (--snp-out) must be given together")
    if out is None and fragments is None and not want_snp:
        raise ValueError("give an output BAM (out / -o), fragments (--fragments), or allele counts (--snp-out)")
    if interleaved and r2 is not None:
        raise ValueError("interleaved pairs come in one file: give r2 or interleaved, not both")
    paired = r2 is not None or interleaved
    if fragments is not None and not paired:
        raise ValueError("fragments require paired-end reads (r2)")
    if fragments is not None and barcode_fastq is None:
        raise ValueError("fragments require barcode_fastq (--barcode-fastq)")
    if barcode_whitelist is not None and barcode_fastq is None:
        raise ValueError("barcode_whitelist requires barcode_fastq (--barcode-fastq)")
    if snp_barcodes is not None and barcode_fastq is None:
        raise ValueError("snp_barcodes (--snp-barcodes) requires barcode_fastq (--barcode-fastq)")
    if interleaved and barcode_fastq is not None:
        raise ValueError("interleaved pairs (-p) cannot be combined with barcode_fastq")

    pool = cp.get_default_memory_pool()
    matcher = (
        BarcodeMatcher(
            barcode_whitelist,
            rc=barcode_rc,
            offset=barcode_offset,
            suffix=barcode_suffix,
        )
        if barcode_fastq is not None
        else None
    )
    # inflating from now on
    groups = read_groups(
        r1,
        r2,
        chunk_size=opt.chunk_size,
        group_bases=group_bases,
        interleaved=interleaved,
        barcode_path=barcode_fastq,
    )
    if not isinstance(index, BwaIndex):
        index = BwaIndex.load(index)
    collector = (
        FragmentCollector(
            index,
            matcher,
            min_mapq=frag_min_mapq,
            shift=frag_shift,
            max_mate_distance=frag_max_dist,
            require_proper_pair=frag_proper_pair,
            require_representative=frag_require_representative,
            min_length=frag_min_length,
            keep_chroms=keep_chroms,
            drop_chroms=drop_chroms,
        )
        if fragments is not None
        else None
    )
    alleles = (
        AlleleCollector(
            index,
            snp_sites,
            matcher,
            barcodes=snp_barcodes,
            sample_name=_rg_sample(rg_line),
            min_mapq=snp_min_mapq,
            min_len=snp_min_len,
            min_count=snp_min_count,
            min_maf=snp_min_maf,
            no_orphan=snp_no_orphan,
            dedup=snp_dedup,
        )
        if want_snp
        else None
    )
    ctx = BamWriter(out, level=level) if out is not None else contextlib.nullcontext()
    with ctx as w:
        if w is not None:
            w.write(bam_header(index, sam_header(index, rg_line, pg_line)))
        for b in groups:
            bm = (
                matcher.match_batch(b.bc_codes, b.bc_quals, b.bc_offsets, b.bc_lengths)
                if matcher is not None
                else None
            )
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
            if collector is not None:
                collector.add(b, jb, al, bm)
            if alleles is not None:
                alleles.add(b, jb, al, bm, paired=paired)
            if w is not None:
                cb_gpu = matcher.resolve_batch_packed(bm) if matcher is not None else None
                bam_bytes = bam_records(
                    index,
                    b,
                    jb,
                    al,
                    rg_line,
                    paired=paired,
                    cb=cb_gpu,
                    cb_len=matcher.cb_len if matcher is not None and matcher.cb_len else 0,
                    cb_suffix=barcode_suffix,
                )
                w.write(bam_bytes)  # compressed and written while the next group is aligned
                del bam_bytes, cb_gpu
            del jb, al, b, bm
    frag_stats = collector.write(fragments, level=level) if collector is not None else None
    snp_stats = alleles.write(snp_out) if alleles is not None else None
    if frag_stats is not None and snp_stats is not None:
        return frag_stats, snp_stats
    if frag_stats is not None:
        return frag_stats
    if snp_stats is not None:
        return snp_stats
    return None
