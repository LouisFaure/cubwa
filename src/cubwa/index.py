"""The bwa index (.bwt, .sa, .pac, .ann, .amb), loaded on the GPU.

cubwa reads indexes built by ``bwa index`` and keeps their layout, so the FM
index walks the same words as bwa (bwt.c).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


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
        raw = np.fromfile(prefix + ".bwt", dtype=np.uint8)
        head = raw[:40].view(np.uint64)
        primary = int(head[0])
        L2 = np.zeros(5, dtype=np.uint64)
        L2[1:] = head[1:5]
        idx = cls(prefix=prefix, primary=primary, L2=L2, seq_len=int(L2[4]), bwt=cp.asarray(raw[40:].view(np.uint32)))
        idx._load_bns()
        if sa:
            idx._load_sa()
        if pac:
            idx._load_pac()
        return idx

    def _load_sa(self) -> None:
        import cupy as cp

        raw = np.fromfile(self.prefix + ".sa", dtype=np.uint64)
        if int(raw[0]) != self.primary or int(raw[6]) != self.seq_len:
            raise ValueError(f"{self.prefix}.sa does not match {self.prefix}.bwt")
        self.sa_intv = int(raw[5])
        n_sa = (self.seq_len + self.sa_intv) // self.sa_intv
        sa = np.empty(n_sa, dtype=np.uint64)
        sa[0] = np.uint64(0xFFFFFFFFFFFFFFFF)
        sa[1:] = raw[7 : 7 + n_sa - 1]
        self.sa = cp.asarray(sa)

    def _load_pac(self) -> None:
        import cupy as cp

        self.pac = cp.asarray(np.fromfile(self.prefix + ".pac", dtype=np.uint8))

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
