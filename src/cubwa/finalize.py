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
    """The end of mem_align1_core: mem_sort_dedup_patch, then ALT marking, read by read (in place)."""
    import cupy as cp

    opt = opt or MemOptions()
    n_reads = int(rr.count.shape[0])
    if not n_reads:
        return rr
    max_len = _kernels.len_bucket(int(cp.asarray(lengths).max()))
    err = cp.zeros(1, cp.int32)
    _kernels.kernel("dedup_regions", max_len)(
        ((n_reads + THREADS - 1) // THREADS,),
        (THREADS,),
        (
            np.int32(n_reads),
            cp.asarray(codes, dtype=cp.uint8),
            cp.asarray(offsets, dtype=cp.int64),
            rr.start,
            rr.count,
            rr.regs,
            index.pac,
            np.int64(index.l_pac),
            cp.asarray([c.is_alt for c in index.contigs], dtype=cp.uint8),
            cp.asarray(score_matrix(opt.a, opt.b)),
            _iopt(opt),
            np.int32(opt.max_chain_gap),
            np.float32(opt.mask_level_redun),
            err,
        ),
    )
    if int(err[0]):
        raise RuntimeError("a region patch spans more reference than cubwa makes room for")
    return rr
