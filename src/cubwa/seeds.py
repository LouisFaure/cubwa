"""Seeding: the SA intervals of the exact matches of each read (mem_collect_intv)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _kernels
from .index import BwaIndex
from .options import MemOptions

INTV_DTYPE = np.dtype([("x0", "<u8"), ("x1", "<u8"), ("x2", "<u8"), ("info", "<u8")])
THREADS = 128
FIRST_CAP = 32  # interval slots per read in the first round
RESIDENT_THREADS = 108 * 1024  # about what fits on an A100 at once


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
    L2 = cp.asarray(index.L2)
    fn = _kernels.kernel("collect_intv", max_len)

    # Each round gives every read cap slots; reads with more intervals are redone with 4x the slots
    counts = cp.zeros(n, dtype=cp.int32)
    rounds = []  # (reads, out, cnt, cap)
    todo = cp.arange(n, dtype=cp.int32)
    cap = FIRST_CAP
    while todo.size:
        m = int(todo.size)
        out = cp.empty(m * cap, dtype=INTV_DTYPE)
        cnt = cp.zeros(m, dtype=cp.int32)
        nxt = cp.zeros(1, dtype=cp.int32)  # the next read to take
        args = (
            index.bwt,
            np.uint64(index.primary),
            L2,
            codes,
            offsets,
            lengths,
            todo,
            np.int32(m),
            out,
            np.int32(cap),
            cnt,
            nxt,
            np.int32(opt.min_seed_len),
            np.int32(opt.split_len),
            np.int32(opt.split_width),
            np.int32(opt.max_mem_intv),
        )
        threads = min(m, RESIDENT_THREADS)  # each thread takes reads until none are left
        fn(((threads + THREADS - 1) // THREADS,), (THREADS,), args)
        ok = cnt <= cap
        counts[todo[ok]] = cnt[ok]
        rounds.append((todo, out, cnt, cap))
        todo = todo[~ok]
        cap *= 4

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
