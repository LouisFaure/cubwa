"""The cubwa command."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from . import __version__


def _parse_chrom_list(value: str | None) -> list[str] | None:
    if value is None:
        return None
    p = Path(value)
    if p.is_file():
        return [ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    return [x.strip() for x in value.split(",") if x.strip()]


def _mem(a) -> None:
    from .mem import mem
    from .options import MemOptions

    opt = MemOptions(chunk_size=a.K)
    pg = f"@PG\tID:cubwa\tPN:cubwa\tVN:{__version__}\tCL:{shlex.join(['cubwa', *sys.argv[1:]])}"
    keep_chroms = _parse_chrom_list(a.keep_chroms)
    drop_chroms = tuple(_parse_chrom_list(a.drop_chroms) or ())
    max_dist = None if a.frag_max_dist == 0 else a.frag_max_dist
    mem(
        a.index,
        a.reads1,
        a.output,
        r2=a.reads2,
        opt=opt,
        rg_line=a.R,
        pg_line=pg,
        group_bases=a.group,
        level=a.level,
        interleaved=a.p,
        barcode_fastq=a.barcode_fastq,
        barcode_whitelist=a.barcode_whitelist,
        barcode_rc=a.barcode_rc,
        barcode_offset=a.barcode_offset,
        barcode_suffix=a.barcode_suffix,
        fragments=a.fragments,
        frag_min_mapq=a.frag_min_mapq,
        frag_max_dist=max_dist,
        frag_proper_pair=a.frag_proper_pair,
        frag_require_representative=not a.frag_no_representative,
        keep_chroms=keep_chroms,
        drop_chroms=drop_chroms,
        snp_sites=a.snp_sites,
        snp_out=a.snp_out,
        snp_barcodes=a.snp_barcodes,
        snp_min_mapq=a.snp_min_mapq,
        snp_min_len=a.snp_min_len,
        snp_min_count=a.snp_min_count,
        snp_min_maf=a.snp_min_maf,
        snp_no_orphan=not a.snp_include_orphans,
        snp_dedup=not a.snp_no_dedup,
    )


def build_parser() -> argparse.ArgumentParser:
    """The parser of the cubwa command (also read by the docs)."""
    p = argparse.ArgumentParser(prog="cubwa", description="Align short reads on the GPU, as bwa mem 0.7.19 does.")
    p.add_argument("--version", action="version", version=f"cubwa {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser(
        "mem",
        help="align reads to a bwa index and write BAM, ATAC fragments, and/or allele counts",
        description="Align single-end or paired-end reads (FASTQ, gzipped or not) to a bwa index, with the "
        "records of bwa mem 0.7.19, writing BAM in input order, sorted ATAC fragments, and/or cellsnp-lite counts.",
    )
    m.add_argument("index", help="prefix of an index built by bwa index")
    m.add_argument(
        "reads1",
        help="FASTQ of the reads, or of read 1: a file, a pipe, an http, https or ftp URL, or - for standard input",
    )
    m.add_argument("reads2", nargs="?", help="FASTQ of read 2, for pairs")
    m.add_argument("-o", "--output", help="BAM file to write (optional when --fragments or --snp-out is given)")
    m.add_argument("-R", metavar="STR", help=r"read group header line such as '@RG\tID:foo\tSM:bar'")
    m.add_argument(
        "-K", type=int, default=10_000_000, help="bases per bwa batch, as bwa's -K (insert sizes are per batch)"
    )
    m.add_argument(
        "-p",
        action="store_true",
        help="reads1 holds interleaved pairs, mates side by side with the same name, as bwa's -p "
        "(every read must have its mate)",
    )
    m.add_argument("--group", type=int, default=100_000_000, help="bases the GPU aligns at once")
    m.add_argument("--level", type=int, default=2, help="BGZF compression level")

    bc = m.add_argument_group("barcodes and ATAC fragments")
    bc.add_argument(
        "--barcode-fastq",
        metavar="FILE",
        help="FASTQ of cell barcodes (e.g. 10x scATAC R2), one read per pair (adds CB:Z: tag to BAM when -o is set)",
    )
    bc.add_argument(
        "--barcode-whitelist",
        metavar="FILE",
        help="barcode whitelist (plain or gzipped, one per line) for 1MM correction and orientation auto-detection",
    )
    bc.add_argument(
        "--barcode-rc",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="reverse-complement barcode reads (default: auto-detect against whitelist, forward without one)",
    )
    bc.add_argument(
        "--barcode-offset",
        type=int,
        default=None,
        help="0-based start offset of the barcode in each barcode read (default: auto-detect 0 vs right-aligned)",
    )
    bc.add_argument(
        "--barcode-suffix",
        default="",
        metavar="STR",
        help="suffix appended to barcodes in output, e.g. '-1' (default: none)",
    )
    bc.add_argument(
        "--fragments",
        metavar="FILE",
        help="write sorted ATAC fragments (chrom, start, end, barcode, count), BGZF when ending in .gz",
    )
    bc.add_argument(
        "--frag-min-mapq",
        type=int,
        default=31,
        help="minimum MAPQ of both mates for fragments (default: 31, matching Cell Ranger MAPQ > 30)",
    )
    bc.add_argument(
        "--frag-max-dist",
        type=int,
        default=5000,
        help="maximum distance between mate alignment starts for fragments; 0 disables (default: 5000)",
    )
    bc.add_argument(
        "--frag-proper-pair",
        action="store_true",
        help="require the proper-pair flag (0x2) on both mates for fragments",
    )
    bc.add_argument(
        "--frag-no-representative",
        action="store_true",
        help="keep duplicate fragment groups even if their highest-scoring representative fails filters",
    )
    bc.add_argument(
        "--keep-chroms",
        metavar="LIST_OR_FILE",
        help="comma-separated contigs (or file, one per line) to keep in fragments",
    )
    bc.add_argument(
        "--drop-chroms",
        metavar="LIST_OR_FILE",
        help="comma-separated contigs (or file, one per line) to exclude from fragments (e.g. chrM)",
    )

    snp = m.add_argument_group("cellsnp allele counts")
    snp.add_argument(
        "--snp-sites",
        metavar="VCF",
        help="VCF of known SNP sites (plain or gzipped) to count alleles on the fly, as cellsnp-lite 1.2.3",
    )
    snp.add_argument(
        "--snp-out",
        metavar="DIR",
        help="output directory for cellSNP.base.vcf, cellSNP.samples.tsv, and cellSNP.tag.{AD,DP,OTH}.mtx",
    )
    snp.add_argument(
        "--snp-barcodes",
        metavar="FILE",
        help="cell barcode list (plain or gzipped, one per line) in output column order (default: all cells seen)",
    )
    snp.add_argument(
        "--snp-min-mapq",
        type=int,
        default=20,
        help="minimum MAPQ of reads counted at SNP sites (default: 20)",
    )
    snp.add_argument(
        "--snp-min-len",
        type=int,
        default=30,
        help="minimum aligned bases (CIGAR M) of reads counted at SNP sites (default: 30)",
    )
    snp.add_argument(
        "--snp-min-count",
        type=int,
        default=20,
        help="minimum total allele count across cells to keep a site (default: 20)",
    )
    snp.add_argument(
        "--snp-min-maf",
        type=float,
        default=0.0,
        help="minimum minor allele fraction to keep a site (default: 0.0)",
    )
    snp.add_argument(
        "--snp-include-orphans",
        action="store_true",
        help="count paired reads even without the proper-pair flag (0x2); by default orphans are skipped",
    )
    snp.add_argument(
        "--snp-no-dedup",
        action="store_true",
        help="count PCR duplicate reads at SNP sites (default: deduplicate as samtools markdup)",
    )
    m.set_defaults(func=_mem)
    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    a = p.parse_args(argv)
    if getattr(a, "p", False) and a.reads2:
        p.error("-p takes one file of interleaved pairs, not reads2")
    want_snp = a.snp_sites is not None or a.snp_out is not None
    if want_snp and (a.snp_sites is None or a.snp_out is None):
        p.error("--snp-sites and --snp-out must be given together")
    if a.output is None and a.fragments is None and not want_snp:
        p.error("at least one of -o/--output, --fragments, or --snp-out is required")
    if a.fragments is not None:
        if not a.reads2 and not a.p:
            p.error("--fragments requires paired-end reads (reads2)")
        if a.barcode_fastq is None:
            p.error("--fragments requires --barcode-fastq")
    if a.barcode_whitelist is not None and a.barcode_fastq is None:
        p.error("--barcode-whitelist requires --barcode-fastq")
    if a.snp_barcodes is not None and a.barcode_fastq is None:
        p.error("--snp-barcodes requires --barcode-fastq")
    if a.p and a.barcode_fastq is not None:
        p.error("-p cannot be combined with --barcode-fastq")
    a.func(a)


if __name__ == "__main__":
    main()
