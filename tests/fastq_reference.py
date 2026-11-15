"""Reference FASTQ reader, in pure Python: the batches cubwa.fastq must give (bseq_read in bwa.c).

A batch holds the reads as columns: the bases as 2-bit codes in one array
(``nst_nt4_table`` of bwa: A C G T as 0 to 3, other bytes as 4, '-' as 5),
with the offset and length of each read.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NT4 = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    NT4[ord(_c)] = NT4[ord(_c.lower())] = _i
NT4[ord("-")] = 5


@dataclass
class ReadBatch:
    """Reads of one batch, on the host. ``codes`` concatenates the reads."""

    names: list[bytes]
    codes: np.ndarray  # uint8
    quals: np.ndarray  # uint8, raw ASCII
    offsets: np.ndarray  # int64, start of each read in codes
    lengths: np.ndarray  # int32
    first_id: int  # index of the first read in the input

    def __len__(self) -> int:
        return len(self.lengths)


def _open(path: str | Path):
    path = str(path)
    return gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")


def _records(path: str | Path) -> Iterator[tuple[bytes, bytes, bytes]]:
    with _open(path) as f:
        while True:
            head = f.readline()
            if not head:
                return
            seq = f.readline().rstrip(b"\r\n")
            f.readline()
            qual = f.readline().rstrip(b"\r\n")
            name = head[1:].split(None, 1)[0] if len(head) > 1 else b""
            # bwa trims a /<digit> suffix of read names (trim_readno in bwa.c)
            if len(name) > 2 and name[-2:-1] == b"/" and name[-1:].isdigit():
                name = name[:-2]
            yield name, seq, qual


def _batch(records, first_id: int) -> ReadBatch:
    names = [r[0] for r in records]
    lengths = np.fromiter((len(r[1]) for r in records), dtype=np.int32, count=len(records))
    offsets = np.zeros(len(records), dtype=np.int64)
    np.cumsum(lengths[:-1], out=offsets[1:])
    seq = np.frombuffer(b"".join(r[1] for r in records), dtype=np.uint8)
    qual = np.frombuffer(b"".join(r[2] for r in records), dtype=np.uint8)
    return ReadBatch(names, NT4[seq], qual.copy(), offsets, lengths, first_id)


def read_batches(
    path: str | Path, path2: str | Path | None = None, chunk_size: int = 10_000_000
) -> Iterator[ReadBatch]:
    """Yield batches of about ``chunk_size`` bases, cut where bwa cuts them.

    With two files, the mates alternate in the batch (read 1, read 2, ...), as
    in bwa. A batch ends once it holds at least ``chunk_size`` bases (of both
    mates) and an even number of reads. Only 4-line FASTQ records are read.
    """
    it1 = _records(path)
    it2 = _records(path2) if path2 else None
    first_id = 0
    while True:
        records, size = [], 0
        for r1 in it1:
            records.append(r1)
            size += len(r1[1])
            if it2 is not None:
                r2 = next(it2, None)
                if r2 is None:
                    raise ValueError(f"{path2} has fewer reads than {path}")
                records.append(r2)
                size += len(r2[1])
            # bwa ends a batch on an even number of reads, also for single-end input
            if size >= chunk_size and len(records) % 2 == 0:
                break
        if not records:
            return
        yield _batch(records, first_id)
        first_id += len(records)
