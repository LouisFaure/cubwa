"""After extension: the regions of each read as bwa's mem_alnreg_t, deduplicated, then turned into records.

Regions live in one array of structs (``REG_DTYPE``, the layout of the
``Reg`` struct of the kernels and of bwa's ``mem_alnreg_t``), grouped by read:
the per-read steps of bwa sort and edit them in place, as bwa does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _kernels
from .extend import Regions, score_matrix
from .index import BwaIndex
from .options import MemOptions

THREADS = 64
DEDUP_WARP_MIN = 4  # reads with more regions dedup with a warp each
DEDUP_WARP_CAPS = (64, 128, 256, 512, 1024, 2048, 3584)  # regions per warp: the buckets of shared memory

REG_DTYPE = np.dtype(
    [("rb", "<i8"), ("re", "<i8")]
    + [
        (f, "<i4")
        for f in [
            "qb",
            "qe",
            "rid",
            "score",
            "truesc",
            "sub",
            "alt_sc",
            "csub",
            "sub_n",
            "w",
            "seedcov",
            "secondary",
            "secondary_all",
            "seedlen0",
            "n_comp",
            "is_alt",
        ]
    ]
    + [("frac_rep", "<f4"), ("pad", "<i4"), ("hash", "<u8")],
    align=True,
)
assert REG_DTYPE.itemsize == 96


@dataclass
class ReadRegions:
    """The regions of a batch, ``regs[start[r] : start[r] + count[r]]`` for read r (array of REG_DTYPE)."""

    regs: object
    start: object  # int64, n_reads + 1: room per read
    count: object  # int32, n_reads: regions in use

    def field(self, name: str):
        """One field of the regions in use, read by read (a copy)."""
        import cupy as cp

        n_reads = int(self.count.shape[0])
        owner = cp.repeat(cp.arange(n_reads, dtype=cp.int64), self.count)
        k = cp.arange(int(owner.shape[0]), dtype=cp.int64)
        first = cp.zeros(n_reads + 1, cp.int64)
        cp.cumsum(self.count, out=first[1:])
        idx = self.start[:-1][owner] + k - first[:-1][owner]
        return self.regs[name][idx]


def _iopt(opt: MemOptions):
    import cupy as cp

    return cp.asarray(
        [opt.a, opt.o_del, opt.e_del, opt.o_ins, opt.e_ins, opt.w, opt.pen_clip5, opt.pen_clip3, opt.zdrop],
        dtype=cp.int32,
    )


def from_extension(rg: Regions) -> ReadRegions:
    """The regions of mem_chain2aln as mem_alnreg_t (the fields bwa does not set yet are 0)."""
    import cupy as cp

    n = len(rg)
    regs = cp.zeros(n, dtype=REG_DTYPE)
    for f in ("rb", "re", "qb", "qe", "rid", "score", "truesc", "w", "seedcov", "seedlen0", "frac_rep"):
        regs[f] = getattr(rg, f)
    count = (rg.start[1:] - rg.start[:-1]).astype(cp.int32)
    return ReadRegions(regs=regs, start=rg.start.copy(), count=count)


def dedup_regions(index: BwaIndex, codes, offsets, lengths, rr: ReadRegions, opt: MemOptions | None = None):
    """The end of mem_align1_core: mem_sort_dedup_patch, then ALT marking, read by read (in place).

    Reads with up to ``DEDUP_WARP_MIN`` regions take a thread each; reads with more take a warp each
    (``dedup_regions_warp``), launched in buckets of list size for the shared memory they need.
    """
    import cupy as cp

    opt = opt or MemOptions()
    n_reads = int(rr.count.shape[0])
    if not n_reads:
        return rr
    max_len = _kernels.len_bucket(int(cp.asarray(lengths).max()))
    err = cp.zeros(1, cp.int32)
    codes = cp.asarray(codes, dtype=cp.uint8)
    offsets = cp.asarray(offsets, dtype=cp.int64)
    alt = cp.asarray([c.is_alt for c in index.contigs], dtype=cp.uint8)
    mat = cp.asarray(score_matrix(opt.a, opt.b))
    iopt = _iopt(opt)
    # the buckets that fit the shared memory of a block on this GPU; longer lists stay with dedup_regions
    caps = tuple(c for c in DEDUP_WARP_CAPS if c * 45 <= _kernels.device_limits()[2]) or (0,)
    bucket = cp.searchsorted(cp.asarray(caps, cp.int32), rr.count)  # first cap >= count
    heavy = (rr.count > DEDUP_WARP_MIN) & (bucket < len(caps))
    common = (rr.start, rr.count, rr.regs, index.pac, np.int64(index.l_pac), alt, mat, iopt)
    tail = (np.int32(opt.max_chain_gap), np.float32(opt.mask_level_redun), err)
    _kernels.kernel("dedup_regions", max_len)(
        ((n_reads + THREADS - 1) // THREADS,),
        (THREADS,),
        (np.int32(n_reads), codes, offsets, *common, *tail, heavy),
    )
    reads = cp.flatnonzero(heavy).astype(cp.int32)
    if reads.size:
        fn = _kernels.kernel("dedup_regions_warp", max_len)
        b = bucket[reads]
        order = cp.argsort(b, kind="stable")
        reads, b = reads[order], b[order]
        ends = cp.searchsorted(b, cp.arange(len(caps), dtype=b.dtype), side="right").get()
        smem_max = 0
        launches = []
        lo = 0
        for k, cap in enumerate(caps):
            hi = int(ends[k])
            if hi > lo:
                per = cap * 45
                wpb = max(1, min(8, (48 << 10) // per))
                launches.append((reads[lo:hi], hi - lo, wpb, per, cap))
                smem_max = max(smem_max, wpb * per)
            lo = hi
        fn.max_dynamic_shared_size_bytes = smem_max
        for part, m, wpb, per, cap in launches:
            fn(
                ((m + wpb - 1) // wpb,),
                (32 * wpb,),
                (np.int32(m), part, codes, offsets, *common, *tail, np.int32(cap)),
                shared_mem=wpb * per,
            )
    if int(err[0]):
        raise RuntimeError("a region patch spans more reference than cubwa makes room for")
    return rr
