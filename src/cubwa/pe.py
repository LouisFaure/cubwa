"""Paired reads: insert sizes per bwa batch (mem_pestat), then mem_sam_pe as jobs.

Mates alternate in a batch (read 2p and 2p + 1). bwa estimates the insert
size distribution per batch of reads it loads (``-K``), so each GPU group
keeps its bwa batches apart for this step. Then, per pair: mate rescue
(Smith-Waterman of a mate around the other's hits), primary hits, pairing,
paired MAPQ, and the records, as jobs for :func:`cubwa.output.reg2aln`.
"""

from __future__ import annotations

import math
from dataclasses import replace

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
# room (regions) of the mate lists of rescue in shared memory, by bucket, and the bytes per region there
RESCUE_BUCKETS = (64, 256, 1024, 3584)
RESCUE_BYTES = 8 * 3 + 4 + 2 * 3 + 2 * 2 + 1
FORCE_REDO = False  # tests only: redo the rescue of every pair with pe_rescue
PRESORT_MIN, PRESORT_MAX = 64, 8192  # lists whose mark_primary sort runs one warp per read
PRESORT_PART = 2_000_000  # regions presorted per launch (scratch: 114 bytes each)
PAIR_WARP_MIN = 8  # pairs with this many hits run pe_pair one warp each
WARPS_PER_SM = 16  # warps of the warp kernels; each loops over its items with its own scratch
PART_REGIONS = 8_000_000  # regions paired at a time (pairs apart): rescue and pairing take ~400 bytes each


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


def _regrow(rr: ReadRegions, room) -> tuple[ReadRegions, object]:
    """The regions with room[r] more slots for read r (the hits rescue may add)."""
    import cupy as cp

    cap = rr.count.astype(cp.int64) + room
    n = int(cap.shape[0])
    start = cp.zeros(n + 1, cp.int64)
    cp.cumsum(cap, out=start[1:])
    regs = cp.zeros(int(start[-1]), dtype=REG_DTYPE)
    if n:  # one warp per read copies its regions, as words (no gathered copy of them on the way)
        _kernels.kernel("copy_regions", 64)(
            ((n * 32 + THREADS - 1) // THREADS,),
            (THREADS,),
            (np.int64(n), rr.start, rr.count, rr.regs, start, regs, np.int32(REG_DTYPE.itemsize // 8)),
        )
    return ReadRegions(regs=regs, start=start, count=rr.count.copy()), cap.astype(cp.int32)


def _rescue(index: BwaIndex, batch, rr0: ReadRegions, pes_gpu, pair_batch_gpu, pes, opt, consts) -> ReadRegions:
    """mem_matesw for every pair: the SW jobs of each pair, their alignments, then the rescue replayed on them.
    Returns the regions after rescue.

    Each job adds one hit at most, so each read gets room for as many hits as jobs rescue it. Pairs whose
    replay needs a job the plan left out are redone by pe_rescue (one warp per pair), with bwa's room."""
    import cupy as cp

    from . import _sw

    n_reads = len(batch)
    n_pairs = n_reads // 2
    mat, iopt, ioo, foo, coef_fac, ipe, ctg_off, ctg_len = consts
    max_len = _kernels.len_bucket(int(batch.lengths.max()))
    n_sm, smem_sm, smem_block = _kernels.device_limits()
    max_warps = n_sm * WARPS_PER_SM
    plan_args = (
        rr0.start, rr0.count, rr0.regs, batch.lengths, pes_gpu, pair_batch_gpu,
        np.int64(index.l_pac), ctg_off, ctg_len, np.int32(len(index.contigs)), mat, iopt, ioo, foo, coef_fac, ipe,
    )  # fmt: skip
    _plan = _kernels.kernel("rescue_plan", max_len)
    many = rr0.count.reshape(-1, 2).sum(axis=1) >= PAIR_WARP_MIN  # these pairs one warp each
    plists = [(cp.flatnonzero(~many).astype(cp.int32), 0), (cp.flatnonzero(many).astype(cp.int32), 1)]

    def plan(*out, plists=plists):
        for pl, warp in plists:
            m = int(pl.size)
            if m:
                grid = ((m + (THREADS // 32 if warp else THREADS) - 1) // (THREADS // 32 if warp else THREADS),)
                _plan(grid, (THREADS,), (np.int32(m), pl, np.int32(warp), *plan_args, *out))

    n_jobs = cp.zeros(n_pairs, cp.int32)
    n_into = cp.zeros(n_reads, cp.int32)
    plan(n_jobs, n_into, np.uint64(0), np.uint64(0))
    rr, cap = _regrow(rr0, n_into.astype(cp.int64))
    del n_into
    jstart = cp.zeros(n_pairs + 1, cp.int64)
    cp.cumsum(n_jobs, out=jstart[1:])
    n_sw = int(jstart[-1])
    jobs = cp.empty(max(n_sw, 1), _sw.SW_JOB_DTYPE)
    plan(n_jobs, np.uint64(0), jstart, jobs)
    del plists, plan
    res = cp.zeros(max(n_sw, 1), _sw.SW_OUT_DTYPE)
    res["status"] = 2
    tables = _sw.score_tables(score_matrix(opt.a, opt.b), opt.o_del, opt.e_del, opt.o_ins, opt.e_ins)
    if n_sw and tables is not None:
        lut, hc, shift, mx_mat = tables
        same_gap = opt.o_del + opt.e_del == opt.o_ins + opt.e_ins
        nseg = _sw.nseg_for(int(batch.lengths.max()))
        nt = _sw.threads_for(nseg)
        _sw.module(nseg, same_gap).get_function("sw_u8_jobs")(
            ((n_sw + nt - 1) // nt,),
            (nt,),
            (
                np.int32(n_sw), jobs, batch.codes, batch.offsets, batch.lengths, index.pac, np.int64(index.l_pac),
                cp.asarray(lut), cp.asarray(hc), np.int32(shift), np.int32(mx_mat), np.int32(opt.a),
                np.int32(opt.min_seed_len * opt.a), res,
            ),
        )  # fmt: skip
    err = cp.zeros(1, cp.int32)
    ok = pes["failed"] == 0
    span = int((pes["high"][ok] - pes["low"][ok]).max()) if ok.any() else 0
    ref_cap = (span + max_len + 64 + 15) // 16 * 16
    seqbuf = (max_len + 16 + 15) // 16 * 16
    rest = cp.flatnonzero(res["status"][:n_sw] != 0).astype(cp.int32)
    if rest.size:  # 16-bit scores, or more rows above minsc than the thread code keeps
        per_warp = (8 * ref_cap + ref_cap + 16 + seqbuf + 15) // 16 * 16
        n_warps = max(2, min(max_warps, int(rest.size) + int(rest.size) % 2))
        _kernels.kernel("sw_jobs_warp", max_len)(
            (n_warps // 2,),
            (64,),
            (
                np.int32(rest.size), rest, jobs, batch.codes, batch.offsets, batch.lengths, index.pac,
                np.int64(index.l_pac), mat, iopt, np.int32(opt.min_seed_len), cp.empty(n_warps * per_warp, cp.uint8),
                np.int64(per_warp), np.int32(ref_cap), res, err,
            ),
        )  # fmt: skip
    redo = cp.zeros(n_pairs, cp.int32)
    listed = cp.flatnonzero(n_jobs).astype(cp.int32)  # pairs without SW jobs keep their regions
    if listed.size and max_len >= 1 << 15:  # the lists of pe_rescue_warp keep qb, qe and score in 16 bits
        redo[listed] = 1
    elif listed.size:
        room = cp.maximum(cap[2 * listed], cap[2 * listed + 1])
        o = cp.argsort(-room)  # the largest lists first: they take longest
        listed, room = listed[o], room[o].get()
        fn = _kernels.kernel("pe_rescue_warp", max_len)
        # the buckets that fit the shared memory of a block on this GPU; longer lists go to pe_rescue
        buckets = [x for x in RESCUE_BUCKETS if x * RESCUE_BYTES <= smem_block] or [0]
        # first pair with room <= each bucket (room decreases along the list)
        bounds = [int(np.searchsorted(-room, -x, side="left")) for x in buckets]
        end = len(room)
        # the buckets run side by side, each on its own stream (buffers allocated on this one first)
        launches = []
        for s_cap, start in zip(buckets, bounds, strict=True):
            part, end = listed[start:end], start
            if not part.size:
                continue
            smem = s_cap * RESCUE_BYTES
            per_sm = max(1, min(32, smem_sm // (smem + 1024)))  # 1 KiB reserved per block
            n_blocks = min(int(part.size), n_sm * per_sm)
            head = cp.zeros(1, cp.int32)
            scratch = cp.empty(n_blocks * s_cap * REG_DTYPE.itemsize, cp.uint8)
            launches.append((s_cap, part, n_blocks, smem, head, scratch))
        main = cp.cuda.get_current_stream()
        ready = main.record()
        streams = []
        if launches:
            fn.max_dynamic_shared_size_bytes = max(x[3] for x in launches)
        for s_cap, part, n_blocks, smem, head, scratch in launches:
            st = cp.cuda.Stream(non_blocking=True)
            st.wait_event(ready)
            with st:
                fn(
                    (n_blocks,),
                    (32,),
                    (
                        np.int32(part.size), part, head, rr0.start, rr0.count, rr0.regs, rr.start, rr.count, cap,
                        rr.regs, batch.lengths, pes_gpu, pair_batch_gpu, np.int64(index.l_pac), ctg_off, ctg_len,
                        np.int32(len(index.contigs)), mat, iopt, ioo, foo, coef_fac, ipe,
                        np.float32(opt.mask_level_redun), jstart, jobs, res, redo, err, scratch, np.int32(s_cap),
                    ),
                    shared_mem=smem,
                )  # fmt: skip
            streams.append(st)
        for st in streams:
            main.wait_event(st.record())
        del launches, streams
        if bounds[-1]:  # lists too long for shared memory
            redo[listed[: bounds[-1]]] = 1
    del jobs, res
    if FORCE_REDO:  # tests: every pair through the slow path
        redo[:] = 1
    pairs = cp.flatnonzero(redo).astype(cp.int32)
    if pairs.size:  # the slow path: the whole rescue of these pairs, one warp per pair, in a side store
        reads = cp.stack([2 * pairs, 2 * pairs + 1], axis=1).reshape(-1).astype(cp.int64)
        count = rr0.count.astype(cp.int64)
        mate = count.reshape(-1, 2)[:, ::-1].reshape(-1)
        room = cp.zeros(n_reads, cp.int64)
        room[reads] = count[reads] + 4 * cp.minimum(mate[reads], opt.max_matesw)  # bwa's room
        owner = cp.repeat(cp.arange(n_reads, dtype=cp.int64), room)
        cap = room.astype(cp.int32)
        side_start = cp.zeros(n_reads + 1, cp.int64)
        cp.cumsum(room, out=side_start[1:])
        side = ReadRegions(
            regs=cp.zeros(int(side_start[-1]), dtype=REG_DTYPE), start=side_start, count=rr0.count.copy()
        )
        k = cp.arange(owner.shape[0], dtype=cp.int64) - side_start[:-1][owner]
        src = k < count[owner]
        side.regs[side_start[:-1][owner[src]] + k[src]] = rr0.regs[rr0.start[:-1][owner[src]] + k[src]]
        del owner, k, src
        pair_cap = int((cap.reshape(-1, 2).sum(axis=1)).max())
        per_warp = 8 * ref_cap + ref_cap + 16 + seqbuf + REG_DTYPE.itemsize * pair_cap + 64
        per_warp = (per_warp + 15) // 16 * 16
        n_warps = max(2, min(max_warps, int(pairs.size) + int(pairs.size) % 2))
        _kernels.kernel("pe_rescue", max_len)(
            (n_warps // 2,),
            (64,),
            (
                np.int32(pairs.size), batch.codes, batch.offsets, batch.lengths, side.start, side.count, cap,
                side.regs,
                pes_gpu, pair_batch_gpu, index.pac, np.int64(index.l_pac), ctg_off, ctg_len,
                np.int32(len(index.contigs)), mat, iopt, ioo, foo, coef_fac, ipe, np.float32(opt.mask_level_redun),
                cp.empty(n_warps * per_warp, cp.uint8), np.int64(per_warp), np.int32(ref_cap), err, pairs,
            ),
        )  # fmt: skip
        # the regions of these reads now live in the side store, after the others
        base = int(rr.regs.shape[0])
        rr.regs = cp.concatenate([rr.regs, side.regs])
        rr.start[reads] = base + side.start[reads]
        rr.count[reads] = side.count[reads]
    if int(err[0]):
        raise RuntimeError(f"mate rescue ran out of scratch room (code {int(err[0])})")
    return rr


def pe_jobs(index: BwaIndex, batch, rr: ReadRegions, pes, pair_batch, opt: MemOptions | None = None) -> Jobs:
    """mem_sam_pe for every pair of a group: the jobs of each read, its mate-info job last.

    The pairs go in parts of about PART_REGIONS regions, which bounds the scratch whatever the size of the
    group (pes holds the insert sizes of whole bwa batches, estimated before).
    """
    import cupy as cp

    opt = opt or MemOptions()
    n_pairs = len(batch) // 2
    regions = cp.zeros(n_pairs + 1, cp.int64)
    cp.cumsum(rr.count.reshape(-1, 2).sum(axis=1, dtype=cp.int64), out=regions[1:])
    regions = regions.get()
    if regions[-1] <= PART_REGIONS:
        return _pe_part(index, batch, rr, pes, pair_batch, opt)
    cuts = np.searchsorted(regions, np.arange(PART_REGIONS, int(regions[-1]), PART_REGIONS), side="right") - 1
    cuts = sorted({0, n_pairs, *(int(c) for c in cuts)})
    jobs, start, n_rec = [], [], []
    n_jobs = 0
    for p0, p1 in zip(cuts[:-1], cuts[1:], strict=True):
        lo, hi = 2 * p0, 2 * p1
        sub = replace(
            batch,
            offsets=batch.offsets[lo:hi],
            lengths=batch.lengths[lo:hi],
            name_offsets=batch.name_offsets[lo:hi],
            name_lengths=batch.name_lengths[lo:hi],
            first_id=batch.first_id + lo,
            bwa_batches=None,
        )
        part = _pe_part(
            index, sub, ReadRegions(rr.regs, rr.start[lo : hi + 1], rr.count[lo:hi]), pes, pair_batch[p0:p1], opt
        )
        part.jobs["read"] += lo
        jobs.append(part.jobs)
        start.append(part.start[:-1] + n_jobs)
        n_rec.append(part.n_rec)
        n_jobs += int(part.jobs.shape[0])
        del part
    start.append(cp.asarray([n_jobs], cp.int64))
    return Jobs(cp.concatenate(jobs), cp.concatenate(start), cp.concatenate(n_rec))


def _pe_part(index: BwaIndex, batch, rr: ReadRegions, pes, pair_batch, opt: MemOptions) -> Jobs:
    import cupy as cp

    n_reads = len(batch)
    n_pairs = n_reads // 2
    max_len = _kernels.len_bucket(int(batch.lengths.max()) if n_reads else 1)
    ioo, foo, coef_fac = _out_opt(opt)
    ipe = cp.asarray([opt.pen_unpaired, opt.max_matesw, opt.max_chain_gap, 0], dtype=cp.int32)
    ctg_off = cp.asarray([c.offset for c in index.contigs], dtype=cp.int64)
    ctg_len = cp.asarray([c.length for c in index.contigs], dtype=cp.int64)
    mat, iopt = cp.asarray(score_matrix(opt.a, opt.b)), _iopt(opt)
    pes_gpu, pair_batch_gpu = cp.asarray(pes), cp.asarray(pair_batch)
    if n_pairs:
        consts = (mat, iopt, ioo, foo, coef_fac, ipe, ctg_off, ctg_len)
        rr = _rescue(index, batch, rr, pes_gpu, pair_batch_gpu, pes, opt, consts)
    # jobs of a read after rescue: its records and XA entries (one per region at most), two more records, and
    # the mate-info job
    jroom = cp.zeros(n_reads + 1, cp.int64)
    cp.cumsum(rr.count.astype(cp.int64) + 3, out=jroom[1:])
    jobs = cp.zeros(int(jroom[-1]), dtype=JOB_DTYPE)
    n_jobs = cp.zeros(n_reads, cp.int32)
    n_rec = cp.zeros(n_reads, cp.int32)
    # the rest, one thread per pair: scratch for mark primary, XA counts, mem_pair's list
    n_pair_regs = rr.count.reshape(-1, 2).sum(axis=1).astype(cp.int64)
    pair_bytes = (4 * (2 * n_pair_regs + 4) + 16 * n_pair_regs + 15) // 16 * 16
    sstart = cp.zeros(n_pairs + 1, cp.int64)
    cp.cumsum(pair_bytes, out=sstart[1:])
    scratch = cp.empty(max(int(sstart[-1]), 16), cp.uint8)
    # the sort of mark_primary for the long lists, one warp per read
    sorted_ = cp.zeros(n_reads, cp.uint8)
    # (and all the reads of the pairs pe_pair_warp takes: its mark_primary needs the sort done)
    warp_pair = cp.repeat(n_pair_regs >= PAIR_WARP_MIN, 2)
    long = (rr.count >= PRESORT_MIN) | (warp_pair & (rr.count >= 2))
    long = cp.flatnonzero(long & (rr.count <= PRESORT_MAX)).astype(cp.int32)
    if long.size:  # in parts of about PRESORT_PART regions: the scratch holds a copy of them
        tstart = cp.zeros(int(long.size) + 1, cp.int64)
        cp.cumsum(rr.count[long], out=tstart[1:])
        cuts = cp.searchsorted(tstart, cp.arange(0, int(tstart[-1]), PRESORT_PART, dtype=cp.int64), side="right")
        cuts = sorted({*(int(x) - 1 for x in cuts.get()), int(long.size)})
        room = int(cp.diff(tstart[cp.asarray(cuts)]).max()) if len(cuts) > 1 else int(tstart[-1])
        tmp, keys, idx = cp.empty(room, dtype=REG_DTYPE), cp.empty(room, cp.uint64), cp.empty(room, cp.uint16)
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            if hi > lo:
                _kernels.kernel("presort_primary", max_len)(
                    ((hi - lo + 3) // 4,),
                    (128,),
                    (
                        np.int32(hi - lo), long[lo:hi], np.int64(batch.first_id // 2 * 2), rr.start, rr.count,
                        rr.regs, tstart[lo:hi] - tstart[lo], tmp, keys, idx, sorted_,
                    ),
                )  # fmt: skip
        del tmp, keys, idx, tstart
    if n_pairs:
        args = (
            np.int64(batch.first_id // 2), rr.start, rr.count, rr.regs, pes_gpu, pair_batch_gpu, np.int64(index.l_pac),
            ctg_off, mat, iopt, ioo, foo, coef_fac, ipe, scratch, sstart, jroom, jobs, n_jobs, n_rec, sorted_,
        )  # fmt: skip
        many = n_pair_regs >= PAIR_WARP_MIN  # these pairs one warp each
        for name, plist, per_block in (("pe_pair", ~many, THREADS), ("pe_pair_warp", many, THREADS // 32)):
            plist = cp.flatnonzero(plist).astype(cp.int32)
            m = int(plist.size)
            if m:
                _kernels.kernel(name, max_len)(
                    ((m + per_block - 1) // per_block,), (THREADS,), (np.int32(m), *args, plist)
                )
        del args  # it holds the regions and the scratch
    del rr, scratch
    return _compact(jobs, jroom[:-1], n_jobs, n_rec)
