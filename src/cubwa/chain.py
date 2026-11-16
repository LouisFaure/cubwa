"""Chaining: seeds on the reference, grouped into chains as bwa mem_chain does.

Three steps on the GPU:

1. the hits of each SA interval, as bwa visits them: ``min(x2, max_occ)`` SA
   rows, spaced by ``x2 // max_occ`` for repetitive seeds;
2. their reference positions and contigs (``bwt_sa``, ``bns_intv2rid``), one
   thread per hit;
3. the chains of each read, one thread per read, in bwa's seed order and with
   bwa's B-tree (kbtree), so chains at the same position come out as in bwa.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _kernels
from .index import BwaIndex
from .options import MemOptions
from .seeds import Intervals

THREADS = 128
PART_HITS = 24_000_000  # hits chained at a time (reads apart): the scratch takes about 150 bytes a hit
KB_NODE_BYTES = 8 * 9 + 4 * (2 + 9 + 10) + 4  # KbNode: 9 key positions, n, internal, 9 keys, 10 children, pad


@dataclass
class Chains:
    """The chains of a batch, as columns on the GPU, in bwa's order within each read.

    Chain ``c`` belongs to read ``read[c]``, starts at ``pos[c]`` (forward-reverse
    coordinate of its first seed) on contig ``rid[c]``, and holds the seeds
    ``seed_start[c]:seed_start[c + 1]``. ``start[r]:start[r + 1]`` are the chains
    of read r. Seeds: reference begin ``seed_rbeg`` (forward-reverse), read begin
    ``seed_qbeg`` and length ``seed_len`` (bwa sets the seed score to its length).
    """

    read: object
    pos: object
    rid: object
    is_alt: object
    frac_rep: object  # float32, per chain (bwa copies the read's value to each chain)
    start: object
    seed_start: object
    seed_rbeg: object
    seed_qbeg: object
    seed_len: object
    weight: object = None  # after filter_chains: mem_chain_weight
    kept: object = None  # after filter_chains: 1 shadowed but kept for MAPQ, 2 overlapping, 3 alone

    def __len__(self) -> int:
        return int(self.read.shape[0])

    def take(self, chains, counts=None) -> Chains:
        """The given chains (global indices), in that order, with their seeds.

        counts: how many of them each read has, when the caller knows (they are then grouped by read, in read
        order); else counted here.
        """
        import cupy as cp

        n_seeds = (self.seed_start[1:] - self.seed_start[:-1])[chains]
        seed_start = cp.zeros(int(chains.shape[0]) + 1, cp.int64)
        cp.cumsum(n_seeds, out=seed_start[1:])
        total = int(seed_start[-1])
        owner = cp.repeat(cp.arange(int(chains.shape[0]), dtype=cp.int64), n_seeds)
        seeds = self.seed_start[chains][owner] + cp.arange(total, dtype=cp.int64) - seed_start[:-1][owner]
        read = self.read[chains]
        n_reads = int(self.start.shape[0]) - 1
        start = cp.zeros(n_reads + 1, cp.int64)
        if counts is None:
            counts = cp.bincount(read, minlength=n_reads)
        cp.cumsum(counts, out=start[1:])
        return Chains(
            read=read,
            pos=self.pos[chains],
            rid=self.rid[chains],
            is_alt=self.is_alt[chains],
            frac_rep=self.frac_rep[chains],
            start=start,
            seed_start=seed_start,
            seed_rbeg=self.seed_rbeg[seeds],
            seed_qbeg=self.seed_qbeg[seeds],
            seed_len=self.seed_len[seeds],
            weight=None if self.weight is None else self.weight[chains],
            kept=None if self.kept is None else self.kept[chains],
        )


def _hits(iv: Intervals, max_occ: int):
    """SA row, interval and count of the hits bwa visits for each interval."""
    import cupy as cp

    x2 = iv.x2
    n_hits = cp.minimum(x2, max_occ).astype(cp.int64)
    step = cp.where(x2 > max_occ, x2 // max_occ, 1).astype(cp.uint64)
    off = cp.zeros(n_hits.shape[0] + 1, cp.int64)
    cp.cumsum(n_hits, out=off[1:])
    total = int(off[-1])
    hiv = cp.repeat(cp.arange(n_hits.shape[0], dtype=cp.int32), n_hits)
    j = cp.arange(total, dtype=cp.int64) - off[:-1][hiv]
    sa_row = iv.x0[hiv] + j.astype(cp.uint64) * step[hiv]
    return sa_row, hiv, off


def chain_reads(index: BwaIndex, iv: Intervals, lengths, opt: MemOptions | None = None) -> Chains:
    """mem_chain for every read of a batch, from its SA intervals (:func:`cubwa.seeds.collect_intervals`).

    The reads are chained in parts of about PART_HITS hits, which bounds the scratch whatever the size of the
    batch (a read with more hits is a part of its own).
    """
    import cupy as cp

    opt = opt or MemOptions()
    lengths = cp.asarray(lengths, dtype=cp.int32)
    n_reads = int(lengths.shape[0])
    hits = cp.zeros(len(iv) + 1, cp.int64)
    cp.cumsum(cp.minimum(iv.x2, opt.max_occ).astype(cp.int64), out=hits[1:])
    hits = hits[iv.start].get()  # before each read, and in all
    if hits[-1] <= PART_HITS:
        return _chain_part(index, iv, lengths, opt)
    cuts = np.searchsorted(hits, np.arange(PART_HITS, int(hits[-1]), PART_HITS), side="right") - 1
    cuts = sorted({0, n_reads, *(int(c) for c in cuts)})
    parts, starts = [], iv.start.get()
    for r0, r1 in zip(cuts[:-1], cuts[1:], strict=True):
        i0, i1 = int(starts[r0]), int(starts[r1])
        sub = Intervals(
            read=iv.read[i0:i1],
            qbeg=iv.qbeg[i0:i1],
            qend=iv.qend[i0:i1],
            x0=iv.x0[i0:i1],
            x1=iv.x1[i0:i1],
            x2=iv.x2[i0:i1],
            start=iv.start[r0 : r1 + 1] - i0,
        )
        parts.append((r0, _chain_part(index, sub, lengths[r0:r1], opt)))
    return _concat(parts)


def _concat(parts) -> Chains:
    """The chains of consecutive parts of a batch, (first read, chains) each, as one."""
    import cupy as cp

    n_chains = n_seeds = 0
    start, seed_start = [], []
    for _r0, c in parts:
        start.append(c.start[:-1] + n_chains)
        seed_start.append(c.seed_start[:-1] + n_seeds)
        n_chains, n_seeds = n_chains + len(c), n_seeds + int(c.seed_start[-1])
    start.append(cp.asarray([n_chains], cp.int64))
    seed_start.append(cp.asarray([n_seeds], cp.int64))

    def cat(name):
        return cp.concatenate([getattr(c, name) for _r0, c in parts])

    return Chains(
        read=cp.concatenate([c.read + np.int32(r0) for r0, c in parts]),
        pos=cat("pos"),
        rid=cat("rid"),
        is_alt=cat("is_alt"),
        frac_rep=cat("frac_rep"),
        start=cp.concatenate(start),
        seed_start=cp.concatenate(seed_start),
        seed_rbeg=cat("seed_rbeg"),
        seed_qbeg=cat("seed_qbeg"),
        seed_len=cat("seed_len"),
    )


def _chain_part(index: BwaIndex, iv: Intervals, lengths, opt: MemOptions) -> Chains:
    import cupy as cp

    n_reads = int(lengths.shape[0])
    L2 = cp.asarray(index.L2)
    offsets = cp.asarray([c.offset for c in index.contigs], dtype=cp.int64)
    contig_alt = cp.asarray([c.is_alt for c in index.contigs], dtype=cp.uint8)
    max_len = _kernels.len_bucket(int(lengths.max()) if n_reads else 1)

    # 1. hits, in bwa's order: intervals in order, then SA rows in order
    sa_row, hiv, ioff = _hits(iv, opt.max_occ)
    n_hits = int(sa_row.shape[0])
    hstart = ioff[iv.start]  # first hit of each read
    hlen = (iv.qend - iv.qbeg)[hiv]

    # 2. reference positions and contigs
    hrbeg = cp.empty(n_hits, cp.int64)
    hrid = cp.empty(n_hits, cp.int32)
    if n_hits:
        _kernels.kernel("locate_hits", max_len, index.wide)(
            ((n_hits + THREADS - 1) // THREADS,),
            (THREADS,),
            (
                index.bwt,
                np.uint64(index.primary),
                L2,
                np.uint64(index.seq_len),
                index.sa,
                index.sa_hi if index.sa_hi is not None else np.uint64(0),
                np.uint64(index.sa_intv),
                offsets,
                np.int32(len(index.contigs)),
                np.int64(index.l_pac),
                sa_row,
                hlen,
                np.int64(n_hits),
                hrbeg,
                hrid,
            ),
        )

    del sa_row, ioff

    # 3. chains: scratch for at most one chain per hit; B-tree nodes hold at least 4 keys, but the root
    hits_per_read = cp.diff(hstart)
    node_cap = hits_per_read // 4 + 2
    nstart = cp.zeros(n_reads + 1, cp.int64)
    cp.cumsum(node_cap, out=nstart[1:])
    nodes = cp.empty(int(nstart[-1]) * KB_NODE_BYTES, cp.uint8)
    cpos, cfr, clr = (cp.empty(n_hits, cp.int64) for _ in range(3))
    crid, cn, cfq, clq, cll, crank = (cp.empty(n_hits, cp.int32) for _ in range(6))
    hit_chain = cp.empty(n_hits, cp.int32)
    n_chains = cp.zeros(n_reads, cp.int32)
    frac_rep = cp.empty(n_reads, cp.float32)
    _kernels.kernel("chain_reads", max_len)(
        ((n_reads + THREADS - 1) // THREADS,),
        (THREADS,),
        (
            np.int32(n_reads),
            lengths,
            iv.start,
            iv.qbeg,
            iv.qend,
            iv.x2,
            hstart,
            hrbeg,
            hrid,
            hiv,
            contig_alt,
            np.int64(index.l_pac),
            np.int32(opt.w),
            np.int32(opt.max_chain_gap),
            np.int32(opt.max_occ),
            np.int32(opt.min_seed_len),
            cpos,
            crid,
            cn,
            cfr,
            cfq,
            clr,
            clq,
            cll,
            nstart,
            nodes,
            hit_chain,
            crank,
            n_chains,
            frac_rep,
        ),
    )

    del nodes, nstart, cfr, clr, cfq, clq, cll  # the B-trees and the chain ends

    # chains in bwa's order: chain c of read r (scratch slot hstart[r] + c) goes to start[r] + rank[c]
    start = cp.zeros(n_reads + 1, cp.int64)
    cp.cumsum(n_chains, out=start[1:])
    total = int(start[-1])
    hread = cp.repeat(cp.arange(n_reads, dtype=cp.int32), hits_per_read)
    slot_used = (cp.arange(n_hits, dtype=cp.int64) - hstart[hread]) < n_chains[hread]
    slots = cp.flatnonzero(slot_used)
    sread = hread[slots]
    dest = start[sread] + crank[slots]
    read = cp.empty(total, cp.int32)
    pos = cp.empty(total, cp.int64)
    rid = cp.empty(total, cp.int32)
    count = cp.empty(total, cp.int64)
    read[dest] = sread
    pos[dest] = cpos[slots]
    rid[dest] = crid[slots]
    count[dest] = cn[slots]

    del cpos, crid, cn, slot_used, slots, sread, dest

    # seeds: the hits that opened or joined a chain, grouped by chain, in hit order within a chain
    joined = cp.flatnonzero(hit_chain >= 0)
    jread = hread[joined]
    jchain = start[jread] + crank[hstart[jread] + hit_chain[joined]]
    del hread, jread, hit_chain, crank
    order = cp.argsort(jchain * max(n_hits, 1) + joined)  # by chain, then hit order
    seeds = joined[order]
    seed_start = cp.zeros(total + 1, cp.int64)
    cp.cumsum(count, out=seed_start[1:])
    return Chains(
        read=read,
        pos=pos,
        rid=rid,
        is_alt=contig_alt[rid] if total else cp.empty(0, cp.uint8),
        frac_rep=frac_rep[read],
        start=start,
        seed_start=seed_start,
        seed_rbeg=hrbeg[seeds],
        seed_qbeg=iv.qbeg[hiv[seeds]],
        seed_len=hlen[seeds],
    )


def _seed_sw_skipped(lengths) -> bool:
    """True when mem_flt_chained_seeds leaves every read alone: it runs only for reads of about 700 bp or more."""
    import cupy as cp

    # min_l = MEM_MINSC_COEF * log(l_query) > MEM_SEEDSW_COEF * l_query, with bwa's float constants
    lq = lengths.astype(cp.float64)
    min_l = float(np.float32(5.5)) * cp.log(lq)
    return bool((min_l > float(np.float32(0.05)) * lq).all())


def filter_chains(chains: Chains, lengths, opt: MemOptions | None = None) -> Chains:
    """mem_chain_flt, then mem_flt_chained_seeds: the chains bwa extends, in its order."""
    import cupy as cp

    opt = opt or MemOptions()
    lengths = cp.asarray(lengths, dtype=cp.int32)
    if opt.min_chain_weight or not _seed_sw_skipped(lengths):
        # mem_flt_chained_seeds rescores short seeds with ksw_align2 for reads of ~700 bp or more
        raise NotImplementedError("reads of about 700 bp or more, or -W, need mem_flt_chained_seeds (ksw_align2)")
    n_reads = int(lengths.shape[0])
    n = len(chains)
    max_len = _kernels.len_bucket(int(lengths.max()) if n_reads else 1)
    w, order, kept, first, lst, beg, end, ws, sel, sel_w, sel_kept = (cp.empty(n, cp.int32) for _ in range(11))
    alt = cp.empty(n, cp.uint8)
    n_sel = cp.zeros(n_reads, cp.int32)
    if n_reads:
        _kernels.kernel("filter_chains", max_len)(
            ((n_reads * 32 + THREADS - 1) // THREADS,),  # one warp per read
            (THREADS,),
            (
                np.int32(n_reads),
                chains.start,
                chains.seed_start,
                chains.seed_rbeg,
                chains.seed_qbeg,
                chains.seed_len,
                chains.is_alt,
                np.int32(opt.min_chain_weight),
                np.float32(opt.mask_level),
                np.float32(opt.drop_ratio),
                np.int32(opt.min_seed_len),
                np.int32(opt.max_chain_gap),
                np.int32(min(opt.max_chain_extend, 2**31 - 1)),
                w,
                order,
                kept,
                first,
                lst,
                beg,
                end,
                ws,
                alt,
                sel,
                sel_w,
                sel_kept,
                n_sel,
            ),
        )
    # slot k of read r (at start[r] + k, k < n_sel[r]) names chain start[r] + sel
    cread = chains.read
    slot = cp.arange(n, dtype=cp.int64) - chains.start[cread]
    used = cp.flatnonzero(slot < n_sel[cread])
    picked = chains.start[cread[used]] + sel[used]
    out = chains.take(picked, counts=n_sel)
    out.weight = sel_w[used]
    out.kept = sel_kept[used]
    return out
