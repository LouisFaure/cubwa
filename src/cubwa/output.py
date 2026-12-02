"""From regions to BAM records: primary hits, mem_reg2sam's records, CIGAR, MD and NM, BAM bytes.

Each call of bwa's ``mem_reg2aln`` is a *job*: a record of a read, or an entry
of a record's XA tag. Jobs get their CIGAR, NM and MD from the global
alignment of bwa (two passes: the band bwa keeps, then the backtrack), and the
records of each read are written as BAM bytes on the GPU.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import numpy as np

from . import _kernels
from .extend import score_matrix
from .finalize import ReadRegions, _iopt
from .index import BwaIndex
from .options import MemOptions

THREADS = 64
WARPS = 4  # warps per block of the reg2aln kernels
CIG_SLOT = 16  # CIGAR operations per job, clipping included, before the jobs that need more are redone
MD_SLOT = 64  # MD bytes per job, likewise


def gdp_bytes(max_len: int) -> int:
    """Shared memory of one warp of reg2aln (GDP_BYTES): query, reference, DP row, backtrack matrix."""
    return max_len + 16 + (max_len + 1024) + 16 + 8 * (max_len + 2) + 8192


JOB_DTYPE = np.dtype(
    [("rb", "<i8"), ("re", "<i8")]
    + [
        (f, "<i4")
        for f in [
            "qb",
            "qe",
            "rid",
            "truesc",
            "w",
            "score",
            "sub",
            "alt_sc",
            "is_alt",
            "flag",
            "mapq",
            "read",
            "kind",
            "rec",
        ]
    ],
    align=True,
)
assert JOB_DTYPE.itemsize == 72


@dataclass
class Jobs:
    """The jobs of a batch, read by read: ``jobs[start[r] : start[r + 1]]``, records first."""

    jobs: object
    start: object  # int64, n_reads + 1
    n_rec: object  # int32, n_reads


@dataclass
class Alignments:
    """mem_reg2aln of each job, as columns: contig, position, strand, CIGAR (bwa's codes MIDSH), NM, MD."""

    rid: object
    pos: object
    rev: object
    n_cigar: object
    nm: object
    md_len: object
    cig_start: object
    cigars: object
    md_start: object
    mds: object


def _out_opt(opt: MemOptions, flag: int = 0):
    import cupy as cp

    ioo = cp.asarray([opt.T, opt.max_XA_hits, opt.max_XA_hits_alt, opt.min_seed_len, 50, flag], dtype=cp.int32)
    foo = cp.asarray([opt.drop_ratio, opt.XA_drop_ratio, opt.mask_level], dtype=cp.float32)
    # mapQ_coef_fac = log(mapQ_coef_len), but bwamem.h declares it int (and mapQ_coef_len float): bwa keeps 3
    return ioo, foo, np.float64(int(math.log(50)))


def _compact(jobs, room_start, n_jobs, n_rec) -> Jobs:
    import cupy as cp

    n_reads = int(n_jobs.shape[0])
    start = cp.zeros(n_reads + 1, cp.int64)
    cp.cumsum(n_jobs, out=start[1:])
    owner = cp.repeat(cp.arange(n_reads, dtype=cp.int64), n_jobs)
    k = cp.arange(int(start[-1]), dtype=cp.int64) - start[:-1][owner]
    return Jobs(jobs=jobs[room_start[owner] + k], start=start, n_rec=n_rec)


def se_jobs(rr: ReadRegions, first_id: int, opt: MemOptions | None = None) -> Jobs:
    """mem_mark_primary_se, then the records and XA entries of mem_reg2sam, for single-end reads."""
    import cupy as cp

    opt = opt or MemOptions()
    n_reads = int(rr.count.shape[0])
    slots = int(rr.start[-1])
    jobs = cp.zeros(slots + n_reads, dtype=JOB_DTYPE)
    scratch = cp.empty(2 * slots + 1, cp.int32)
    n_jobs = cp.zeros(n_reads, cp.int32)
    n_rec = cp.zeros(n_reads, cp.int32)
    ioo, foo, coef_fac = _out_opt(opt)
    if n_reads:
        _kernels.kernel("finalize_se", 64)(
            ((n_reads + THREADS - 1) // THREADS,),
            (THREADS,),
            (
                np.int32(n_reads),
                np.int64(first_id),
                rr.start,
                rr.count,
                rr.regs,
                scratch,
                cp.asarray(score_matrix(opt.a, opt.b)),
                _iopt(opt),
                ioo,
                foo,
                coef_fac,
                jobs,
                n_jobs,
                n_rec,
            ),
        )
    room = rr.start[:-1] + cp.arange(n_reads, dtype=cp.int64)
    return _compact(jobs, room, n_jobs, n_rec)


def reg2aln(index: BwaIndex, codes, offsets, lengths, jb: Jobs, opt: MemOptions | None = None) -> Alignments:
    """CIGAR, NM, MD and position of every job (mem_reg2aln)."""
    import cupy as cp

    opt = opt or MemOptions()
    codes = cp.asarray(codes, dtype=cp.uint8)
    offsets = cp.asarray(offsets, dtype=cp.int64)
    lengths = cp.asarray(lengths, dtype=cp.int32)
    max_len = _kernels.len_bucket(int(lengths.max()) if lengths.size else 1)
    jobs = jb.jobs
    n = int(jobs.shape[0])
    mat, iopt = cp.asarray(score_matrix(opt.a, opt.b)), _iopt(opt)
    # one warp per job, WARPS per block, each with its shared memory (gdp_bytes)
    grid = ((n + WARPS - 1) // WARPS,)
    smem = WARPS * gdp_bytes(max_len)
    w_final = cp.zeros(n, cp.int32)
    z_bytes = cp.zeros(n, cp.int64)
    err = cp.zeros(1, cp.int32)
    if n:
        fn = _kernels.kernel("reg2aln_band", max_len)
        fn.max_dynamic_shared_size_bytes = smem
        fn(
            grid,
            (32 * WARPS,),
            (np.int32(n), jobs, codes, offsets, index.pac, np.int64(index.l_pac), mat, iopt, w_final, z_bytes, err),
            shared_mem=smem,
        )
    if int(err[0]):
        raise RuntimeError("an alignment spans more reference than cubwa makes room for")
    mapped = (jobs["kind"] != 2) & (jobs["kind"] != 4)

    def starts(sizes):
        out = cp.zeros(n + 1, cp.int64)
        cp.cumsum(sizes, out=out[1:])
        return out

    z_start = starts(z_bytes)
    z_all = cp.empty(max(int(z_start[-1]), 1), cp.uint8)
    rid, rev, ncig, nm, mdlen = (cp.zeros(n, cp.int32) for _ in range(5))
    pos = cp.zeros(n, cp.int64)
    fn = _kernels.kernel("reg2aln_cigar", max_len)
    fn.max_dynamic_shared_size_bytes = smem
    ctg_off = cp.asarray([c.offset for c in index.contigs], dtype=cp.int64)

    def run(cig_start, cigars, md_start, mds, tlist, z_all=z_all):
        m = n if tlist is None else int(tlist.size)
        if m:
            fn(
                ((m + WARPS - 1) // WARPS,),
                (32 * WARPS,),
                (
                    np.int32(m), jobs, codes, offsets, lengths, index.pac, np.int64(index.l_pac), ctg_off,
                    np.int32(len(index.contigs)), mat, iopt, w_final, z_start, z_all, cig_start, cigars, md_start, mds,
                    rid, pos, rev, ncig, nm, mdlen, np.uint64(0) if tlist is None else tlist,
                ),
                shared_mem=smem,
            )  # fmt: skip

    # A few CIGAR operations and MD bytes per job; the jobs that need more are redone with room for their span
    cig_start = starts(cp.where(mapped, CIG_SLOT, 0))
    md_start = starts(cp.where(mapped, MD_SLOT, 0))
    cigars = cp.empty(max(int(cig_start[-1]), 1), cp.uint32)
    mds = cp.empty(max(int(md_start[-1]), 1), cp.uint8)
    run(cig_start, cigars, md_start, mds, None)
    over = cp.flatnonzero(ncig < 0).astype(cp.int32)
    if over.size:
        span = (jobs["qe"] - jobs["qb"]).astype(cp.int64) + (jobs["re"] - jobs["rb"])
        big = cp.zeros(n, cp.bool_)
        big[over] = True
        cig2, md2 = starts(cp.where(big, span + 3, 0)), starts(cp.where(big, 4 * span + 16, 0))
        cigars2 = cp.empty(max(int(cig2[-1]), 1), cp.uint32)
        mds2 = cp.empty(max(int(md2[-1]), 1), cp.uint8)
        run(cig2, cigars2, md2, mds2, over)
        cig_start[over] = int(cigars.size) + cig2[over]
        md_start[over] = int(mds.size) + md2[over]
        cigars = cp.concatenate([cigars, cigars2])
        mds = cp.concatenate([mds, mds2])
    del z_all
    return Alignments(rid, pos, rev, ncig, nm, mdlen, cig_start, cigars, md_start, mds)


def _contig_names(index: BwaIndex):
    import cupy as cp

    names = [c.name.encode() for c in index.contigs]
    off = np.zeros(len(names) + 1, np.int64)
    np.cumsum([len(x) for x in names], out=off[1:])
    return cp.asarray(np.frombuffer(b"".join(names), np.uint8)), cp.asarray(off)


def _rg_id(rg_line: str | None) -> bytes:
    if not rg_line:
        return b""
    for field in rg_line.replace("\\t", "\t").split("\t"):
        if field.startswith("ID:"):
            return field[3:].encode()
    raise ValueError("the read group line has no ID")


def bam_records(
    index: BwaIndex,
    batch,
    jb: Jobs,
    al: Alignments,
    rg_line: str | None = None,
    flag: int = 0,
    paired: bool = False,
    cb=None,
    cb_len: int = 0,
    cb_suffix: str = "",
):
    """The BAM records of a batch, as bytes on the GPU (cupy uint8). Paired: mates alternate, each read's
    last job is its mate-info job. Optional ``cb`` holds packed 2-bit barcodes (int64, -1 for none) per pair
    (when ``paired``) or per read, written as ``CB:Z:`` tags."""
    import cupy as cp

    n_reads = len(batch)
    ctg_names, ctg_off = _contig_names(index)
    rg = _rg_id(rg_line)
    rg_gpu = cp.asarray(np.frombuffer(rg or b"\0", np.uint8))
    cb_sfx = cb_suffix.encode()
    cb_sfx_gpu = cp.asarray(np.frombuffer(cb_sfx or b"\0", np.uint8))
    cb_arg = np.uint64(0) if cb is None else cp.asarray(cb, dtype=cp.int64)
    n_jobs = (jb.start[1:] - jb.start[:-1]).astype(cp.int32)
    sizes = cp.zeros(n_reads, cp.int64)
    fn = _kernels.kernel("bam_records", 64)
    grid = ((n_reads + THREADS - 1) // THREADS,)

    def args(out, out_off):
        return (
            np.int32(paired),
            np.int32(n_reads),
            jb.start,
            n_jobs,
            jb.n_rec,
            jb.jobs,
            al.rid,
            al.pos,
            al.rev,
            al.n_cigar,
            al.nm,
            al.md_len,
            al.cig_start,
            al.cigars,
            al.md_start,
            al.mds,
            ctg_names,
            ctg_off,
            batch.names,
            batch.name_offsets,
            batch.name_lengths,
            batch.codes,
            batch.quals,
            batch.offsets,
            batch.lengths,
            rg_gpu,
            np.int32(len(rg)),
            np.int32(flag),
            cb_arg,
            np.int32(cb_len),
            cb_sfx_gpu,
            np.int32(len(cb_sfx)),
            sizes,
            out,
            out_off,
        )

    if not n_reads:
        return cp.empty(0, cp.uint8)
    null = cp.zeros(1, cp.uint8)
    fn(grid, (THREADS,), args(np.uint64(0), cp.zeros(1, cp.int64)))
    out_off = cp.zeros(n_reads + 1, cp.int64)
    cp.cumsum(sizes, out=out_off[1:])
    out = cp.empty(int(out_off[-1]), cp.uint8)
    fn(grid, (THREADS,), args(out, out_off))
    del null
    return out


def sam_header(index: BwaIndex, rg_line: str | None = None, pg_line: str | None = None) -> str:
    """The SAM header bwa mem writes (bwa_print_sam_hdr)."""
    lines = ["@HD\tVN:1.5\tSO:unsorted\tGO:query"]
    for c in index.contigs:
        lines.append(f"@SQ\tSN:{c.name}\tLN:{c.length}" + ("\tAH:*" if c.is_alt else ""))
    if rg_line:
        lines.append(rg_line.replace("\\t", "\t"))
    if pg_line:
        lines.append(pg_line)
    return "".join(x + "\n" for x in lines)


def bam_header(index: BwaIndex, text: str) -> bytes:
    """The BAM header block: magic, SAM text, references."""
    t = text.encode()
    out = [b"BAM\1", struct.pack("<i", len(t)), t, struct.pack("<i", len(index.contigs))]
    for c in index.contigs:
        name = c.name.encode() + b"\0"
        out += [struct.pack("<i", len(name)), name, struct.pack("<i", c.length)]
    return b"".join(out)
