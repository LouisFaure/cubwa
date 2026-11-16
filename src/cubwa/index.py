"""The bwa index (.bwt, .sa, .pac, .ann, .amb), loaded on the GPU.

cubwa reads indexes built by ``bwa index`` and keeps their layout, so the FM
index walks the same words as bwa (bwt.c).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CHUNK = 64 << 20  # bytes per read of the index files


def _to_gpu(path: str, dst, file_off: int, nbytes: int, dst_off: int = 0) -> None:
    """Bytes [file_off, file_off + nbytes) of a file into the GPU array dst at byte dst_off.

    The file is read in chunks into pinned buffers by parallel preads (cubam's reader), each chunk copied to
    the GPU as it comes: no copy of the whole file on the host.
    """
    import cupy as cp
    from cubam.bgzf import _ChunkReader

    reader = _ChunkReader(path, CHUNK)
    pos = 0
    try:
        for slot, n, _eof in reader:
            lo, hi = max(pos, file_off), min(pos + n, file_off + nbytes)
            if lo < hi:
                src = reader.host(slot)[lo - pos : hi - pos]
                cp.cuda.runtime.memcpy(dst.data.ptr + dst_off + lo - file_off, src.ctypes.data, hi - lo, 1)
            reader.release(slot)
            pos += n
            if pos >= file_off + nbytes:
                break
    finally:
        reader.close()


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
    symbols, as bwa writes it. ``L2`` is the cumulative base count C(),
    ``primary`` the row of the sentinel.
    """

    prefix: str
    primary: int
    L2: np.ndarray  # uint64[5]
    seq_len: int
    bwt: object  # cupy uint32
    sa_intv: int = 0
    sa: object = None  # cupy uint64, sa[0] = -1 as in bwt_restore_sa
    pac: object = None  # cupy uint8, 4 bases per byte, forward strand
    l_pac: int = 0
    contigs: list[Contig] = field(default_factory=list)
    holes: np.ndarray | None = None  # (offset, length, base) of runs of N, from .amb

    @classmethod
    def load(cls, prefix: str | Path, sa: bool = True, pac: bool = True) -> BwaIndex:
        import cupy as cp

        prefix = str(prefix)
        path = prefix + ".bwt"
        head = np.fromfile(path, dtype=np.uint64, count=5)
        primary = int(head[0])
        L2 = np.zeros(5, dtype=np.uint64)
        L2[1:] = head[1:5]
        size = Path(path).stat().st_size - 40
        bwt = cp.empty(size // 4, dtype=cp.uint32)
        _to_gpu(path, bwt, 40, size)
        idx = cls(prefix=prefix, primary=primary, L2=L2, seq_len=int(L2[4]), bwt=bwt)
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
        n_sa = (self.seq_len + self.sa_intv) // self.sa_intv
        sa = cp.empty(n_sa, dtype=cp.uint64)
        sa[0] = np.uint64(0xFFFFFFFFFFFFFFFF)
        _to_gpu(path, sa, 7 * 8, (n_sa - 1) * 8, dst_off=8)
        self.sa = sa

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
