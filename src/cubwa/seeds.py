"""Seeding: the SA intervals of the exact matches of each read (mem_collect_intv)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _kernels
from .index import BwaIndex
from .options import MemOptions

INTV_DTYPE = np.dtype([("x0", "<u8"), ("x1", "<u8"), ("x2", "<u8"), ("info", "<u8")])
THREADS = 64  # slightly faster than 128 or 256 on an A100
FIRST_CAP = 32  # interval slots per read of the first and third passes
JOB_CAP = 16  # interval slots per job of the second pass
LIST_CAP = 96  # intervals in the lists of bwt_smem1 in a job (past it, the read is redone)
MERGE_CAP = 64  # intervals of a read in all, past which it is redone (_kernels.py has the same)
HEAVY_CAP = 256  # then for the reads that had more
WARPS = 4  # warps per block of collect_intv_warp


@dataclass
class Intervals:
    """SA intervals of a batch, as columns on the GPU, grouped by read and sorted as bwa sorts them.

    ``x0`` is the SA interval of the match, ``x1`` that of its reverse
    complement, ``x2`` their size (the number of hits). ``qbeg`` and ``qend``
    are the match on the read. ``read`` is the read index in the batch, and
    ``start[r]:start[r + 1]`` the intervals of read r.
    """

    read: object
    qbeg: object
    qend: object
    x0: object
    x1: object
    x2: object
    start: object

    def __len__(self) -> int:
        return int(self.read.shape[0])


def collect_intervals(index: BwaIndex, codes, offsets, lengths, opt: MemOptions | None = None) -> Intervals:
    """Run the three seeding passes of bwa mem on every read of a batch.

    ``codes``, ``offsets`` and ``lengths`` describe the reads (see
    :class:`cubwa.fastq.ReadBatch`), on the host or the GPU.
    """
    import cupy as cp

    opt = opt or MemOptions()
    codes = cp.asarray(codes, dtype=cp.uint8)
    offsets = cp.asarray(offsets, dtype=cp.int64)
    lengths = cp.asarray(lengths, dtype=cp.int32)
    n = int(lengths.shape[0])
    max_len = _kernels.len_bucket(int(lengths.max()) if n else 1)
    if int(index.L2[4]) >= 1 << 36:
        raise ValueError("cubwa seeding needs a BWT shorter than 2^36")
    L2 = cp.asarray(index.L2)
    grid = ((n + THREADS - 1) // THREADS,)

    def args(reads, m, out, cap, cnt):
        return (
            index.bwt,
            np.uint64(index.primary),
            L2,
            codes,
            offsets,
            lengths,
            reads,
            np.int32(m),
            out,
            np.int32(cap),
            cnt,
            np.int32(opt.min_seed_len),
            np.int32(opt.split_len),
            np.int32(opt.split_width),
            np.int32(opt.max_mem_intv),
        )

    # First and third passes, one thread per read, FIRST_CAP slots (a read with more stops early). Then the second
    # pass as jobs, one per long SMEM, one warp per job. The reads that do not fit (the repetitive ones) are redone
    # one warp per read, all passes, with HEAVY_CAP slots, then with as many as they need.
    smem = WARPS * 2 * (max_len + 1) * INTV_DTYPE.itemsize
    allr = cp.arange(n, dtype=cp.int32)
    out = cp.empty(n * FIRST_CAP, dtype=INTV_DTYPE)
    cnt = cp.zeros(n, dtype=cp.int32)
    n_first = cp.zeros(n, dtype=cp.int32)
    if n:
        first = _kernels.kernel("collect_intv", max_len, index.wide)
        first(grid, (THREADS,), (*args(allr, n, out, FIRST_CAP, cnt), n_first))
    jobs = _kernels.kernel("reseed_jobs", max_len)
    njob = cp.zeros(n, dtype=cp.int32)
    null = np.uint64(0)
    jargs = (np.int32(n), out, np.int32(FIRST_CAP), cnt, n_first, np.int32(opt.split_len), np.int32(opt.split_width))
    if n:
        jobs(grid, (THREADS,), (*jargs, njob, null, null, null))
    jstart = cp.zeros(n + 1, dtype=cp.int64)
    cp.cumsum(njob, out=jstart[1:])
    nj = int(jstart[-1])
    job_read = cp.empty(nj, dtype=cp.int32)
    job_k = cp.empty(nj, dtype=cp.int32)
    jout = cp.empty(max(nj, 1) * JOB_CAP, dtype=INTV_DTYPE)
    jcount = cp.zeros(nj, dtype=cp.int32)
    if nj:
        jobs(grid, (THREADS,), (*jargs, njob, jstart, job_read, job_k))
        reseed = _kernels.kernel("reseed_warp", max_len, index.wide)
        lcap = min(LIST_CAP, max_len + 1)
        rsm = WARPS * 2 * lcap * INTV_DTYPE.itemsize
        reseed.max_dynamic_shared_size_bytes = rsm
        rgrid, rblock = ((nj + WARPS - 1) // WARPS,), (32 * WARPS,)
        reseed(
            rgrid,
            rblock,
            (
                *args(allr, nj, out, FIRST_CAP, cnt)[:7],
                np.int32(nj),
                job_read,
                job_k,
                out,
                np.int32(FIRST_CAP),
                jout,
                np.int32(JOB_CAP),
                jcount,
                np.int32(opt.min_seed_len),
                np.int32(lcap),
            ),
            shared_mem=rsm,
        )
    del njob
    counts = cnt.copy()
    cp.add.at(counts, job_read, jcount)
    bad = (cnt > FIRST_CAP) | (counts > MERGE_CAP)
    bad[job_read[jcount > JOB_CAP]] = True
    counts[bad] = 0

    rounds = []  # (reads, out, cnt, cap)
    todo = cp.flatnonzero(bad).astype(cp.int32)
    cap = HEAVY_CAP
    heavy = _kernels.kernel("collect_intv_warp", max_len, index.wide)
    heavy.max_dynamic_shared_size_bytes = smem
    while todo.size:
        m = int(todo.size)
        hout = cp.empty(m * cap, dtype=INTV_DTYPE)
        hcnt = cp.zeros(m, dtype=cp.int32)
        heavy(((m + WARPS - 1) // WARPS,), (32 * WARPS,), args(todo, m, hout, cap, hcnt), shared_mem=smem)
        ok = hcnt <= cap
        counts[todo[ok]] = hcnt[ok]
        rounds.append((todo, hout, hcnt, cap))
        todo = todo[~ok]
        cap = max(cap * 2, int(hcnt[~ok].max()) if todo.size else 0)

    start = cp.zeros(n + 1, dtype=cp.int64)
    cp.cumsum(counts, out=start[1:])
    total = int(start[-1])
    cols = Intervals(
        read=cp.empty(total, cp.int32),
        qbeg=cp.empty(total, cp.int32),
        qend=cp.empty(total, cp.int32),
        x0=cp.empty(total, cp.uint64),
        x1=cp.empty(total, cp.uint64),
        x2=cp.empty(total, cp.uint64),
        start=start,
    )
    light = cp.flatnonzero(~bad).astype(cp.int32)
    if light.size:
        _kernels.kernel("merge_intv", max_len)(
            ((int(light.size) + THREADS - 1) // THREADS,),
            (THREADS,),
            (
                np.int32(light.size),
                light,
                out,
                np.int32(FIRST_CAP),
                cnt,
                jstart,
                jout,
                np.int32(JOB_CAP),
                jcount,
                start,
                cols.x0,
                cols.x1,
                cols.x2,
                cols.qbeg,
                cols.qend,
                cols.read,
            ),
        )
    scatter = _kernels.kernel("scatter_intv", max_len)
    for reads, out, cnt, cap in rounds:
        m = int(reads.size)
        scatter(
            ((m + THREADS - 1) // THREADS,),
            (THREADS,),
            (
                out,
                np.int32(cap),
                cnt,
                reads,
                np.int32(m),
                start,
                cols.x0,
                cols.x1,
                cols.x2,
                cols.qbeg,
                cols.qend,
                cols.read,
            ),
        )
    return cols
