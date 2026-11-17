"""The cubwa command."""

from __future__ import annotations

import argparse
import shlex
import sys

from . import __version__


def _mem(a) -> None:
    from .mem import mem
    from .options import MemOptions

    opt = MemOptions(chunk_size=a.K)
    pg = f"@PG\tID:cubwa\tPN:cubwa\tVN:{__version__}\tCL:{shlex.join(['cubwa', *sys.argv[1:]])}"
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
    )


def build_parser() -> argparse.ArgumentParser:
    """The parser of the cubwa command (also read by the docs)."""
    p = argparse.ArgumentParser(prog="cubwa", description="Align short reads on the GPU, as bwa mem 0.7.19 does.")
    p.add_argument("--version", action="version", version=f"cubwa {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser(
        "mem",
        help="align reads to a bwa index and write a BAM file",
        description="Align single-end or paired-end reads (FASTQ, gzipped or not) to a bwa index, with the "
        "records of bwa mem 0.7.19, and write them as BAM in input order.",
    )
    m.add_argument("index", help="prefix of an index built by bwa index")
    m.add_argument(
        "reads1",
        help="FASTQ of the reads, or of read 1: a file, a pipe, an http, https or ftp URL, or - for standard input",
    )
    m.add_argument("reads2", nargs="?", help="FASTQ of read 2, for pairs")
    m.add_argument("-o", "--output", required=True, help="BAM file to write")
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
    m.set_defaults(func=_mem)
    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    a = p.parse_args(argv)
    if getattr(a, "p", False) and a.reads2:
        p.error("-p takes one file of interleaved pairs, not reads2")
    a.func(a)


if __name__ == "__main__":
    main()
