"""Paired reads: insert sizes per bwa batch (mem_pestat), then mem_sam_pe as jobs.

Mates alternate in a batch (read 2p and 2p + 1). bwa estimates the insert
size distribution per batch of reads it loads (``-K``), so each GPU group
keeps its bwa batches apart for this step. Then, per pair: mate rescue
(Smith-Waterman of a mate around the other's hits), primary hits, pairing,
paired MAPQ, and the records, as jobs for :func:`cubwa.output.reg2aln`.
"""

from __future__ import annotations

import math

import numpy as np

from . import _kernels
from .extend import score_matrix
from .finalize import REG_DTYPE, ReadRegions, _iopt
from .index import BwaIndex
from .options import MemOptions
from .output import JOB_DTYPE, Jobs, _compact, _out_opt

PES_DTYPE = np.dtype([("low", "<i4"), ("high", "<i4"), ("failed", "<i4"), ("avg", "<f8"), ("std", "<f8")], align=True)
assert PES_DTYPE.itemsize == 32
THREADS = 64
MAX_WARPS = 108 * 16  # warps of pe_finalize; each loops over pairs with its own scratch


def _pes_of(isize: np.ndarray) -> tuple:
    """mem_pestat for one orientation: (failed, low, high, avg, std), with bwa's arithmetic."""
    q = np.sort(isize)
    n = len(q)
    if n < 10:  # MIN_DIR_CNT
        return 1, 0, 0, 0.0, 0.0
    p25, p50, p75 = (int(q[int(f * n + 0.499)]) for f in (0.25, 0.50, 0.75))
    del p50
    low = int(p25 - 2.0 * (p75 - p25) + 0.499)  # OUTLIER_BOUND
    low = max(low, 1)
    high = int(p75 + 2.0 * (p75 - p25) + 0.499)
    sel = q[(q >= low) & (q <= high)].astype(np.float64)
    x = len(sel)
    avg = float(np.cumsum(sel)[-1]) / x  # bwa adds left to right
    std = math.sqrt(float(np.cumsum((sel - avg) * (sel - avg))[-1]) / x)
    low = int(p25 - 3.0 * (p75 - p25) + 0.499)  # MAPPING_BOUND
    high = int(p75 + 3.0 * (p75 - p25) + 0.499)
    if low > avg - 4.0 * std:  # MAX_STDDEV
        low = int(avg - 4.0 * std + 0.499)
    if high < avg + 4.0 * std:
        high = int(avg + 4.0 * std + 0.499)
    low = max(low, 1)
    return 0, low, high, avg, std


def pestat(index: BwaIndex, rr: ReadRegions, bwa_batches, opt: MemOptions | None = None):
    """mem_pestat of each bwa batch of a group: PES_DTYPE[n_batches * 4], and the batch of each pair."""
    import cupy as cp

    opt = opt or MemOptions()
    n_pairs = int(rr.count.shape[0]) // 2
    dirs = cp.empty(n_pairs, cp.int32)
    isize = cp.empty(n_pairs, cp.int64)
    if n_pairs:
        _kernels.kernel("pe_candidates", 64)(
            ((n_pairs + THREADS - 1) // THREADS,),
            (THREADS,),
            (
                np.int32(n_pairs),
                rr.start,
                rr.count,
                rr.regs,
                np.int64(index.l_pac),
                np.float32(opt.mask_level),
                np.int32(opt.min_seed_len),
                np.int32(opt.a),
                np.int32(opt.max_ins),
                dirs,
                isize,
            ),
        )
    dirs, isize = dirs.get(), isize.get()
    bounds = np.asarray(bwa_batches) // 2
    pes = np.zeros((len(bounds) - 1) * 4, dtype=PES_DTYPE)
    pair_batch = np.zeros(n_pairs, np.int32)
    for b in range(len(bounds) - 1):
        s, e = int(bounds[b]), int(bounds[b + 1])
        pair_batch[s:e] = b
        counts = []
        for d in range(4):
            q = isize[s:e][dirs[s:e] == d]
            counts.append(len(q))
            failed, low, high, avg, std = _pes_of(q)
            pes[4 * b + d] = (low, high, failed, avg, std)
        mx = max(counts)
        for d in range(4):  # MIN_DIR_RATIO
            if pes[4 * b + d]["failed"] == 0 and counts[d] < mx * 0.05:
                pes[4 * b + d]["failed"] = 1
    return pes, pair_batch


def _regrow(rr: ReadRegions, opt: MemOptions) -> tuple[ReadRegions, object]:
    """The regions with room per read for mate rescue: 4 hits per rescue call, max_matesw calls per mate."""
    import cupy as cp

    count = rr.count.astype(cp.int64)
    mate = count.reshape(-1, 2)[:, ::-1].reshape(-1)
    cap = count + 4 * cp.minimum(mate, opt.max_matesw)
    start = cp.zeros(cap.shape[0] + 1, cp.int64)
    cp.cumsum(cap, out=start[1:])
    regs = cp.zeros(int(start[-1]), dtype=REG_DTYPE)
    owner = cp.repeat(cp.arange(cap.shape[0], dtype=cp.int64), count)
    first = cp.zeros(cap.shape[0] + 1, cp.int64)
    cp.cumsum(count, out=first[1:])
    k = cp.arange(int(first[-1]), dtype=cp.int64) - first[:-1][owner]
    regs[start[:-1][owner] + k] = rr.regs[rr.start[:-1][owner] + k]
    return ReadRegions(regs=regs, start=start, count=rr.count.copy()), cap.astype(cp.int32)


def pe_jobs(index: BwaIndex, batch, rr: ReadRegions, pes, pair_batch, opt: MemOptions | None = None) -> Jobs:
    """mem_sam_pe for every pair of a group: the jobs of each read, its mate-info job last."""
    import cupy as cp

    opt = opt or MemOptions()
    n_reads = len(batch)
    n_pairs = n_reads // 2
    rr, cap = _regrow(rr, opt)
    max_len = _kernels.len_bucket(int(batch.lengths.max()) if n_reads else 1)
    # widest window of mate rescue: high - low of an orientation, plus the mate
    ok = pes["failed"] == 0
    span = int((pes["high"][ok] - pes["low"][ok]).max()) if ok.any() else 0
    ref_cap = (span + max_len + 64 + 15) // 16 * 16
    pair_cap = int((cap.reshape(-1, 2).sum(axis=1)).max()) if n_pairs else 0
    seqbuf = (max_len + 16 + 15) // 16 * 16
    per_warp = 8 * ref_cap + ref_cap + 16 + seqbuf + REG_DTYPE.itemsize * pair_cap + 64
    per_warp = (per_warp + 15) // 16 * 16
    n_warps = max(2, min(MAX_WARPS, n_pairs + n_pairs % 2))
    wscratch = cp.empty(n_warps * per_warp, cp.uint8)
    jroom = cp.zeros(n_reads + 1, cp.int64)
    cp.cumsum(cap.astype(cp.int64) + 3, out=jroom[1:])
    jobs = cp.zeros(int(jroom[-1]), dtype=JOB_DTYPE)
    n_jobs = cp.zeros(n_reads, cp.int32)
    n_rec = cp.zeros(n_reads, cp.int32)
    err = cp.zeros(1, cp.int32)
    ioo, foo, coef_fac = _out_opt(opt)
    ipe = cp.asarray([opt.pen_unpaired, opt.max_matesw, opt.max_chain_gap, 0], dtype=cp.int32)
    ctg_off = cp.asarray([c.offset for c in index.contigs], dtype=cp.int64)
    mat, iopt = cp.asarray(score_matrix(opt.a, opt.b)), _iopt(opt)
    pes_gpu, pair_batch_gpu = cp.asarray(pes), cp.asarray(pair_batch)
    if n_pairs:  # mate rescue: one warp per pair
        _kernels.kernel("pe_rescue", max_len)(
            (n_warps // 2,),
            (64,),
            (
                np.int32(n_pairs),
                batch.codes,
                batch.offsets,
                batch.lengths,
                rr.start,
                rr.count,
                cap,
                rr.regs,
                pes_gpu,
                pair_batch_gpu,
                index.pac,
                np.int64(index.l_pac),
                ctg_off,
                cp.asarray([c.length for c in index.contigs], dtype=cp.int64),
                np.int32(len(index.contigs)),
                mat,
                iopt,
                ioo,
                foo,
                coef_fac,
                ipe,
                np.float32(opt.mask_level_redun),
                wscratch,
                np.int64(per_warp),
                np.int32(ref_cap),
                err,
            ),
        )
    del wscratch
    # the rest, one thread per pair: scratch for mark primary, XA counts, mem_pair's list
    n_pair_regs = rr.count.reshape(-1, 2).sum(axis=1).astype(cp.int64)
    pair_bytes = (4 * (2 * n_pair_regs + 4) + 16 * n_pair_regs + 15) // 16 * 16
    sstart = cp.zeros(n_pairs + 1, cp.int64)
    cp.cumsum(pair_bytes, out=sstart[1:])
    scratch = cp.empty(max(int(sstart[-1]), 16), cp.uint8)
    if n_pairs:
        _kernels.kernel("pe_pair", max_len)(
            ((n_pairs + THREADS - 1) // THREADS,),
            (THREADS,),
            (
                np.int32(n_pairs),
                np.int64(batch.first_id // 2),
                rr.start,
                rr.count,
                rr.regs,
                pes_gpu,
                pair_batch_gpu,
                np.int64(index.l_pac),
                ctg_off,
                mat,
                iopt,
                ioo,
                foo,
                coef_fac,
                ipe,
                scratch,
                sstart,
                jroom,
                jobs,
                n_jobs,
                n_rec,
            ),
        )
    if int(err[0]):
        raise RuntimeError(f"mate rescue ran out of scratch room (code {int(err[0])})")
    return _compact(jobs, jroom[:-1], n_jobs, n_rec)
