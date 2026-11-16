"""Options of bwa mem, with its defaults (mem_opt_init in bwamem.c)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MemOptions:
    """The options of ``bwa mem`` 0.7.19 that cubwa implements, with bwa's defaults.

    The names are those of bwa's ``mem_opt_t``. The output is checked against bwa with these defaults, apart from
    ``chunk_size`` (``-K``, bases per batch).
    """

    a: int = 1  # match score
    b: int = 4  # mismatch penalty
    o_del: int = 6
    e_del: int = 1
    o_ins: int = 6
    e_ins: int = 1
    w: int = 100  # band width
    T: int = 30  # minimum score to output
    zdrop: int = 100
    pen_unpaired: int = 17
    pen_clip5: int = 5
    pen_clip3: int = 5
    max_mem_intv: int = 20  # the LAST-like third seeding pass; 0 turns it off
    min_seed_len: int = 19  # -k
    split_width: int = 10  # -y is max_mem_intv; this one has no flag
    max_occ: int = 500  # -c
    max_chain_gap: int = 10000
    max_ins: int = 10000
    mask_level: float = 0.50
    drop_ratio: float = 0.50  # -D
    XA_drop_ratio: float = 0.80
    split_factor: float = 1.5  # -r
    chunk_size: int = 10_000_000  # -K
    max_XA_hits: int = 5
    max_XA_hits_alt: int = 200
    max_matesw: int = 50  # -m
    mask_level_redun: float = 0.95
    min_chain_weight: int = 0  # -W
    max_chain_extend: int = 1 << 30

    @property
    def split_len(self) -> int:
        """Seeds at least this long are re-seeded in the second pass."""
        return int(self.min_seed_len * self.split_factor + 0.499)
