"""Seed extension: alignment regions from the chains, as bwa mem_chain2aln does.

One thread per read, in bwa's order: chains in order, seeds by score within a
chain, each seed skipped when an earlier region of the read already covers it,
else extended left and right with ``ksw_extend2`` (banded, retried with twice
the band when the first band looks too narrow).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _kernels
from .chain import Chains
from .index import BwaIndex
from .options import MemOptions

THREADS = 64


def score_matrix(a: int, b: int) -> np.ndarray:
    """bwa_fill_scmat: a on the diagonal, -b off it, -1 for N."""
    mat = np.full((5, 5), -1, dtype=np.int8)
    mat[:4, :4] = -b
    np.fill_diagonal(mat[:4, :4], a)
    return mat.ravel()


@dataclass
class Regions:
    """Alignment regions of a batch, as columns on the GPU, in bwa's order within each read.

    Region ``i`` of read ``read[i]`` aligns the read ``[qb, qe)`` to the
    forward-reverse reference ``[rb, re)`` on contig ``rid``, with the best local
    score ``score`` and the score of the aligned region ``truesc``; ``w`` is the
    band used, ``seedcov`` the seed bases it covers, ``seedlen0`` its first seed,
    ``chain`` the chain it comes from. ``start[r]:start[r + 1]`` are read r's.
    """

    read: object
    rb: object
    re: object
    qb: object
    qe: object
    rid: object
    score: object
    truesc: object
    w: object
    seedcov: object
    seedlen0: object
    frac_rep: object
    chain: object
    start: object

    def __len__(self) -> int:
        return int(self.read.shape[0])


def extend_chains(index: BwaIndex, codes, offsets, lengths, chains: Chains, opt: MemOptions | None = None) -> Regions:
    """mem_chain2aln for all chains of every read of a batch (after :func:`cubwa.chain.filter_chains`)."""
    import cupy as cp

    opt = opt or MemOptions()
    codes = cp.asarray(codes, dtype=cp.uint8)
    offsets = cp.asarray(offsets, dtype=cp.int64)
    lengths = cp.asarray(lengths, dtype=cp.int32)
    n_reads = int(lengths.shape[0])
    max_len = _kernels.len_bucket(int(lengths.max()) if n_reads else 1)
    seeds_per_read = chains.seed_start[chains.start[1:]] - chains.seed_start[chains.start[:-1]]
    rstart = cp.zeros(n_reads + 1, cp.int64)
    cp.cumsum(seeds_per_read, out=rstart[1:])
    cap = int(rstart[-1])
    rb, re = cp.empty(cap, cp.int64), cp.empty(cap, cp.int64)
    qb, qe, rid, score, truesc, w, seedcov, seedlen0, chain = (cp.empty(cap, cp.int32) for _ in range(9))
    frac_rep = cp.empty(cap, cp.float32)
    n_reg = cp.zeros(n_reads, cp.int32)
    srt = cp.empty(max(int(chains.seed_start[-1]), 1), cp.uint64)
    iopt = cp.asarray(
        [opt.a, opt.o_del, opt.e_del, opt.o_ins, opt.e_ins, opt.w, opt.pen_clip5, opt.pen_clip3, opt.zdrop],
        dtype=cp.int32,
    )
    if n_reads:
        # the reads with the most seeds first: they run alongside the others instead of after them
        order = cp.argsort(-seeds_per_read, kind="stable").astype(cp.int32)
        # reference rows per warp: a DP runs at most qlen + band + 1 rows, the band at most 2w
        ref_cap = (max_len + 2 * opt.w + 2 + 15) // 16 * 16
        _kernels.kernel("extend_chains_warp", max_len)(
            ((n_reads * 32 + THREADS - 1) // THREADS,),  # one warp per read
            (THREADS,),
            (
                np.int32(n_reads),
                codes,
                offsets,
                lengths,
                chains.start,
                chains.rid,
                chains.frac_rep,
                chains.seed_start,
                chains.seed_rbeg,
                chains.seed_qbeg,
                chains.seed_len,
                index.pac,
                np.int64(index.l_pac),
                cp.asarray([c.offset for c in index.contigs], dtype=cp.int64),
                cp.asarray([c.length for c in index.contigs], dtype=cp.int64),
                np.int32(len(index.contigs)),
                cp.asarray(score_matrix(opt.a, opt.b)),
                iopt,
                srt,
                rstart,
                rb,
                re,
                qb,
                qe,
                rid,
                score,
                truesc,
                w,
                seedcov,
                seedlen0,
                chain,
                frac_rep,
                n_reg,
                np.int32(ref_cap),
                order,
            ),
            shared_mem=THREADS // 32 * (ref_cap + 8 * (max_len + 1) + 4 * max_len + 16),
        )
    # keep the filled slots: slot k of read r, k < n_reg[r]
    start = cp.zeros(n_reads + 1, cp.int64)
    cp.cumsum(n_reg, out=start[1:])
    owner = cp.repeat(cp.arange(n_reads, dtype=cp.int32), seeds_per_read)
    used = cp.flatnonzero((cp.arange(cap, dtype=cp.int64) - rstart[:-1][owner]) < n_reg[owner])
    return Regions(
        read=owner[used],
        rb=rb[used],
        re=re[used],
        qb=qb[used],
        qe=qe[used],
        rid=rid[used],
        score=score[used],
        truesc=truesc[used],
        w=w[used],
        seedcov=seedcov[used],
        seedlen0=seedlen0[used],
        frac_rep=frac_rep[used],
        chain=chain[used],
        start=start,
    )
