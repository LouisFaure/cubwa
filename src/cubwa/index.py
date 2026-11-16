"""The bwa index (.bwt, .sa, .pac, .ann, .amb), loaded on the GPU.

cubwa reads indexes built by ``bwa index`` and keeps their layout, so the FM
index walks the same words as bwa (bwt.c).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CHUNK = 64 << 20  # bytes per read of the index files
WIDE_BLOCK = 64  # bytes of a 128-symbol BWT block as bwa writes it: 4 64-bit counts, 8 words of symbols
BLOCK = 48  # the same block with 32-bit counts

_COMPACT_SOURCE = r"""
typedef unsigned long long u64;
typedef unsigned int u32;

// BWT blocks: 4 64-bit counts and 8 words, to 4 32-bit counts (their low halves) and the same 8 words
extern "C" __global__ void compact_bwt(const u32* src, long long n_blocks, u32* dst) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks * 12) return;
    long long b = i / 12;
    int j = (int)(i - b * 12);
    dst[i] = src[b * 16 + (j < 4 ? 2 * j : j + 4)];
}

// SA values first .. first + n: their low 32 bits to lo, bit 32 to hi (hi zeroed before)
extern "C" __global__ void compact_sa(const u64* src, long long n, long long first, u32* lo, u32* hi) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u64 v = src[i];
    long long g = first + i;
    lo[g] = (u32)v;
    if (v >> 32 & 1) atomicOr(hi + (g >> 5), 1u << (g & 31));
}
"""


def _chunks(path: str, file_off: int, nbytes: int):
    """Bytes [file_off, file_off + nbytes) of a file, as pinned host arrays in order.

    The file is read in chunks into pinned buffers by parallel preads (cubam's reader): no copy of the whole
    file on the host. Each array is valid until the next one is asked for.
    """
    from cubam.bgzf import _ChunkReader

    reader = _ChunkReader(path, CHUNK)
    pos = 0
    try:
        for slot, n, _eof in reader:
            lo, hi = max(pos, file_off), min(pos + n, file_off + nbytes)
            if lo < hi:
                yield reader.host(slot)[lo - pos : hi - pos]
            reader.release(slot)
            pos += n
            if pos >= file_off + nbytes:
                break
    finally:
        reader.close()


def _to_gpu(path: str, dst, file_off: int, nbytes: int, dst_off: int = 0) -> None:
    """Bytes [file_off, file_off + nbytes) of a file into the GPU array dst at byte dst_off."""
    import cupy as cp

    at = dst.data.ptr + dst_off
    for src in _chunks(path, file_off, nbytes):
        cp.cuda.runtime.memcpy(at, src.ctypes.data, src.nbytes, 1)
        at += src.nbytes


def _staged(path: str, file_off: int, nbytes: int, unit: int, convert) -> None:
    """Bytes [file_off, file_off + nbytes) of a file, through a GPU buffer of CHUNK bytes, in whole units.

    convert(buf, n, first) gets the units first .. first + n of the range, at the start of the uint8 GPU
    array buf, and must be done with them before it returns (on the current stream). A last partial unit is
    padded with zeros.
    """
    import cupy as cp

    buf = cp.empty(CHUNK + unit, cp.uint8)
    fill = done = 0
    for src in _chunks(path, file_off, nbytes):
        while src.nbytes:
            take = min(src.nbytes, CHUNK + unit - fill)
            cp.cuda.runtime.memcpy(buf.data.ptr + fill, src.ctypes.data, take, 1)
            src, fill = src[take:], fill + take
            n = fill // unit
            if n:
                convert(buf, n, done)
                done, rest = done + n, fill - n * unit
                if rest:  # the start of the next unit, to the front
                    buf[:rest] = buf[n * unit : fill]
                fill = rest
    if fill:
        buf[fill:unit] = 0
        convert(buf, 1, done)


@dataclass
class Contig:
    name: str
    offset: int  # start in the concatenated forward reference
    length: int
    n_ambs: int
    is_alt: bool


@dataclass
class BwaIndex:
    """FM index of a bwa index prefix, on the GPU.

    ``bwt`` holds the BWT with the occurrence counts interleaved every 128
    symbols. ``L2`` is the cumulative base count C(), ``primary`` the row of
    the sentinel.

    The index is compact unless ``wide``: the counts take 32 bits instead of
    bwa's 64 (48 bytes a block instead of 64), and the sampled SA values their
    low 32 bits in ``sa``, bit 32 in ``sa_hi``, one bit per value. That needs
    every base count below 2^32 and a BWT shorter than 2^33, which holds for
    references up to 4 Gbp (GRCh38: 3.6 GiB on the GPU instead of 5.1 GiB).
    Wide, the layout is bwa's: 64-bit counts and SA values. The kernels that
    read the index are built for one layout or the other.
    """

    prefix: str
    primary: int
    L2: np.ndarray  # uint64[5]
    seq_len: int
    bwt: object  # cupy uint32
    sa_intv: int = 0
    sa: object = None  # cupy uint32 (compact) or uint64 (wide, sa[0] = -1 as in bwt_restore_sa)
    sa_hi: object = None  # cupy uint32, bit 32 of the SA values (compact)
    wide: bool = False
    pac: object = None  # cupy uint8, 4 bases per byte, forward strand
    l_pac: int = 0
    contigs: list[Contig] = field(default_factory=list)
    holes: np.ndarray | None = None  # (offset, length, base) of runs of N, from .amb

    @classmethod
    def load(cls, prefix: str | Path, sa: bool = True, pac: bool = True, wide: bool | None = None) -> BwaIndex:
        """Load an index; wide: bwa's layout (default: only when the reference is too long for the compact one)."""
        import cupy as cp

        prefix = str(prefix)
        path = prefix + ".bwt"
        head = np.fromfile(path, dtype=np.uint64, count=5)
        primary = int(head[0])
        L2 = np.zeros(5, dtype=np.uint64)
        L2[1:] = head[1:5]
        seq_len = int(L2[4])
        fits = int(np.diff(L2.astype(np.int64)).max()) < 1 << 32 and seq_len < 1 << 33
        if wide is None:
            wide = not fits
        elif not wide and not fits:
            raise ValueError(f"{prefix}: the reference is too long for the compact index")
        size = Path(path).stat().st_size - 40  # bwa ends it with a partial block, then the counts of one more
        if wide:
            bwt = cp.empty(size // 4, dtype=cp.uint32)
            _to_gpu(path, bwt, 40, size)
        else:
            bwt = cp.empty(-(-size // WIDE_BLOCK) * BLOCK // 4, dtype=cp.uint32)
            convert = _compact_kernel("compact_bwt")

            def blocks(buf, n, first):
                convert(((n * 12 + 255) // 256,), (256,), (buf, np.int64(n), bwt[first * BLOCK // 4 :]))

            _staged(path, 40, size, WIDE_BLOCK, blocks)
        idx = cls(prefix=prefix, primary=primary, L2=L2, seq_len=seq_len, bwt=bwt, wide=wide)
        idx._load_bns()
        if sa:
            idx._load_sa()
        if pac:
            idx._load_pac()
        return idx

    def _load_sa(self) -> None:
        import cupy as cp

        path = self.prefix + ".sa"
        head = np.fromfile(path, dtype=np.uint64, count=7)
        if int(head[0]) != self.primary or int(head[6]) != self.seq_len:
            raise ValueError(f"{self.prefix}.sa does not match {self.prefix}.bwt")
        self.sa_intv = int(head[5])
        if self.sa_intv & (self.sa_intv - 1):
            raise ValueError(f"{path}: the SA interval must be a power of 2")
        n_sa = (self.seq_len + self.sa_intv) // self.sa_intv
        if self.wide:
            sa = cp.empty(n_sa, dtype=cp.uint64)
            sa[0] = np.uint64(0xFFFFFFFFFFFFFFFF)
            _to_gpu(path, sa, 7 * 8, (n_sa - 1) * 8, dst_off=8)
            self.sa = sa
            return
        # compact: the kernels read sa[0] = -1 without looking at these arrays
        lo = cp.zeros(n_sa, dtype=cp.uint32)
        hi = cp.zeros((n_sa + 31) // 32, dtype=cp.uint32)
        convert = _compact_kernel("compact_sa")

        def values(buf, n, first):
            convert(((n + 255) // 256,), (256,), (buf, np.int64(n), np.int64(first + 1), lo, hi))

        _staged(path, 7 * 8, (n_sa - 1) * 8, 8, values)
        self.sa, self.sa_hi = lo, hi

    def _load_pac(self) -> None:
        import cupy as cp

        path = self.prefix + ".pac"
        size = Path(path).stat().st_size
        self.pac = cp.empty(size, dtype=cp.uint8)
        _to_gpu(path, self.pac, 0, size)

    def _load_bns(self) -> None:
        lines = Path(self.prefix + ".ann").read_text().splitlines()
        l_pac, n_seqs, _seed = (int(v) for v in lines[0].split())
        self.l_pac = l_pac
        for k in range(n_seqs):
            name_line, info_line = lines[1 + 2 * k], lines[2 + 2 * k]
            gi, name, *anno = name_line.split(" ", 2)
            offset, length, n_ambs = (int(v) for v in info_line.split())
            self.contigs.append(Contig(name, offset, length, n_ambs, is_alt=False))
        amb = Path(self.prefix + ".amb").read_text().split()
        n_holes = int(amb[2])
        self.holes = np.array(
            [(int(amb[3 + 3 * i]), int(amb[4 + 3 * i]), ord(amb[5 + 3 * i])) for i in range(n_holes)],
            dtype=np.int64,
        ).reshape(-1, 3)
        alt = Path(self.prefix + ".alt")
        if alt.exists():
            names = {ln.split("\t")[0] for ln in alt.read_text().splitlines() if ln and not ln.startswith("@")}
            for c in self.contigs:
                c.is_alt = c.name in names


def _compact_kernel(name: str):
    import cupy as cp

    return cp.RawKernel(_COMPACT_SOURCE, name)
