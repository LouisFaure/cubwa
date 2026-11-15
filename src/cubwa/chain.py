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
KB_NODE_BYTES = 4 * (2 + 9 + 10)  # KbNode: n, internal, 9 keys, 10 children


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

    def __len__(self) -> int:
        return int(self.read.shape[0])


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
    """mem_chain for every read of a batch, from its SA intervals (:func:`cubwa.seeds.collect_intervals`)."""
    import cupy as cp

    opt = opt or MemOptions()
    lengths = cp.asarray(lengths, dtype=cp.int32)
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
        _kernels.kernel("locate_hits", max_len)(
            ((n_hits + THREADS - 1) // THREADS,),
            (THREADS,),
            (
                index.bwt,
                np.uint64(index.primary),
                L2,
                np.uint64(index.seq_len),
                index.sa,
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

    # seeds: the hits that opened or joined a chain, grouped by chain, in hit order within a chain
    joined = cp.flatnonzero(hit_chain >= 0)
    jread = hread[joined]
    jchain = start[jread] + crank[hstart[jread] + hit_chain[joined]]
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
