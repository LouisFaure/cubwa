"""Read gzipped FASTQ in the batches of bwa mem, parsed on the GPU.

A host thread inflates each file in large chunks (ISA-L when available, else
zlib), ahead of the GPU. The GPU finds the lines, splits the records and
encodes the bases with ``nst_nt4_table`` of bwa (A C G T as 0 to 3, other
bytes as 4, '-' as 5). Batches are cut where ``bseq_read`` (bwa.c) cuts them:
once a batch holds at least ``chunk_size`` bases and an even number of reads.
With two files, mates alternate in the batch (read 1, read 2, ...).

Only 4-line FASTQ records are read, as written by Illumina software.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NT4 = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    NT4[ord(_c)] = NT4[ord(_c.lower())] = _i
NT4[ord("-")] = 5

CHUNK_BYTES = 64 << 20  # inflated bytes per host read

_SOURCE = r"""
extern "C" {

__device__ __forceinline__ bool is_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}

// Split the records of a chunk: record k spans lines 4k to 4k+3, nl holds the newline offsets
__global__ void fastq_records(const unsigned char* d, const long long* nl, long long n,
                              long long* name_off, int* name_len, long long* seq_off, int* seq_len,
                              long long* qual_off, int* bad) {
    long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    long long h0 = k == 0 ? 0 : nl[4 * k - 1] + 1, h1 = nl[4 * k];
    long long s0 = h1 + 1, s1 = nl[4 * k + 1];
    long long p0 = s1 + 1;
    long long q0 = nl[4 * k + 2] + 1, q1 = nl[4 * k + 3];
    if (s1 > s0 && d[s1 - 1] == '\r') --s1;
    if (q1 > q0 && d[q1 - 1] == '\r') --q1;
    if (h1 <= h0 || d[h0] != '@' || d[p0] != '+' || s1 - s0 != q1 - q0) { atomicExch(bad, 1); return; }
    // kseq: the name ends at the first space; bwa trims a /<digit> suffix (trim_readno)
    long long e = h0 + 1;
    while (e < h1 && !is_space(d[e])) ++e;
    long long l = e - (h0 + 1);
    if (l > 2 && d[e - 2] == '/' && d[e - 1] >= '0' && d[e - 1] <= '9') l -= 2;
    name_off[k] = h0 + 1; name_len[k] = (int)l;
    seq_off[k] = s0; seq_len[k] = (int)(s1 - s0);
    qual_off[k] = q0;
}

// dst[dst_off[i] : +len[i]] = table(src[src_off[i] : +len[i]]), one warp per span
__global__ void gather_spans(const unsigned char* __restrict__ src, unsigned char* __restrict__ dst,
                             const long long* __restrict__ src_off, const long long* __restrict__ dst_off,
                             const int* __restrict__ len, long long n, const unsigned char* __restrict__ table) {
    long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (w >= n) return;
    const unsigned char* s = src + src_off[w];
    unsigned char* t = dst + dst_off[w];
    for (int i = lane; i < len[w]; i += 32) t[i] = table ? table[s[i]] : s[i];
}

}
"""

_module = None


def _kernel(name: str):
    global _module
    import cupy as cp

    if _module is None:
        _module = cp.RawModule(code=_SOURCE)
    return _module.get_function(name)


@dataclass
class ReadBatch:
    """Reads of one batch, as columns on the GPU.

    ``codes`` concatenates the bases of the reads as 2-bit codes and ``quals``
    their raw ASCII qualities, both at ``offsets``; ``names`` concatenates the
    read names, at ``name_offsets``.
    """

    codes: object  # cupy uint8
    quals: object  # cupy uint8
    offsets: object  # cupy int64
    lengths: object  # cupy int32
    names: object  # cupy uint8
    name_offsets: object  # cupy int64
    name_lengths: object  # cupy int32
    first_id: int  # index of the first read in the input (mates counted apart)
    # start of each bwa batch in this batch, and the end: bwa estimates insert sizes per bwa batch
    bwa_batches: object = None

    def __len__(self) -> int:
        return int(self.lengths.shape[0])

    def name(self, i: int) -> bytes:
        o, n = int(self.name_offsets[i]), int(self.name_lengths[i])
        return self.names[o : o + n].get().tobytes()


@dataclass
class _Records:
    """Parsed records of one file, in order, pointing into ``data`` (GPU)."""

    data: object
    start: object  # int64, first byte of each record
    name_off: object
    name_len: object
    seq_off: object
    seq_len: object
    qual_off: object

    def __len__(self) -> int:
        return int(self.seq_len.shape[0])

    @classmethod
    def empty(cls) -> _Records:
        import cupy as cp

        i64, i32 = cp.empty(0, cp.int64), cp.empty(0, cp.int32)
        return cls(cp.empty(0, cp.uint8), i64, i64, i32, i64, i32, i64)

    def tail(self, k: int) -> _Records:
        """Records from k on, with the bytes before them dropped."""
        import cupy as cp

        if k >= len(self):
            return _Records.empty()
        base = int(self.start[k])
        shift = [a[k:] - base if a.dtype == cp.int64 else a[k:] for a in self._cols()]
        return _Records(self.data[base:], *shift)

    def head(self, k: int) -> _Records:
        return _Records(self.data, *(a[:k] for a in self._cols()))

    def _cols(self):
        return self.start, self.name_off, self.name_len, self.seq_off, self.seq_len, self.qual_off

    def extend(self, other: _Records) -> _Records:
        import cupy as cp

        if not len(self):
            return other
        n = int(self.data.shape[0])
        cols = [
            cp.concatenate([a, b + n if a.dtype == cp.int64 else b])
            for a, b in zip(self._cols(), other._cols(), strict=True)
        ]
        return _Records(cp.concatenate([self.data, other.data]), *cols)


def _open(path: str | Path):
    path = str(path)
    if path.endswith(".gz"):
        try:
            from isal import igzip

            return igzip.open(path, "rb")
        except ImportError:
            import gzip

            return gzip.open(path, "rb")
    return open(path, "rb")


def _inflated_chunks(path: str | Path, chunk_bytes: int, depth: int = 3) -> Iterator[bytes]:
    """Inflated chunks of a file, read by a host thread ahead of the consumer."""
    q: queue.Queue = queue.Queue(maxsize=depth)

    def work():
        try:
            with _open(path) as f:
                while True:
                    b = f.read(chunk_bytes)
                    q.put(b)
                    if not b:
                        return
        except BaseException as e:  # noqa: BLE001 - re-raised in the consumer
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    while True:
        b = q.get()
        if isinstance(b, BaseException):
            raise b
        if not b:
            return
        yield b


def _parse(buf: bytes):
    """Parse the whole records of buf on the GPU; return them and the bytes after them."""
    import cupy as cp

    d = cp.asarray(np.frombuffer(buf, dtype=np.uint8))
    nl = cp.flatnonzero(d == 10)
    n = int(nl.shape[0]) // 4
    end = int(nl[4 * n - 1]) + 1 if n else 0
    name_off = cp.empty(n, cp.int64)
    seq_off = cp.empty(n, cp.int64)
    qual_off = cp.empty(n, cp.int64)
    name_len = cp.empty(n, cp.int32)
    seq_len = cp.empty(n, cp.int32)
    bad = cp.zeros(1, cp.int32)
    if n:
        _kernel("fastq_records")(
            ((n + 127) // 128,), (128,), (d, nl, np.int64(n), name_off, name_len, seq_off, seq_len, qual_off, bad)
        )
        if int(bad[0]):
            raise ValueError("not a 4-line FASTQ file (only 4-line records are read)")
    start = cp.zeros(n, cp.int64)
    if n > 1:
        start[1:] = nl[3 : 4 * (n - 1) : 4] + 1
    return _Records(d[:end], start, name_off, name_len, seq_off, seq_len, qual_off), buf[end:]


def _records(path: str | Path, chunk_bytes: int) -> Iterator[_Records]:
    tail = b""
    for chunk in _inflated_chunks(path, chunk_bytes):
        recs, tail = _parse(tail + chunk)
        if len(recs):
            yield recs
    if tail.strip():
        recs, rest = _parse(tail if tail.endswith(b"\n") else tail + b"\n")
        if rest.strip():
            raise ValueError(f"{path} ends in an incomplete FASTQ record")
        yield recs


def _gather(parts, lens, table=None):
    """Concatenate spans taken from several buffers, in the order given by their destinations."""
    import cupy as cp

    total = int(lens.sum()) if lens.size else 0
    out = cp.empty(total, cp.uint8)
    dst_off = cp.zeros(lens.shape[0], cp.int64)
    if lens.size > 1:
        cp.cumsum(lens[:-1], out=dst_off[1:])
    for src, src_off, sel in parts:  # sel: positions in the output of the spans of this buffer
        n = int(sel.shape[0])
        if n:
            _kernel("gather_spans")(
                ((n * 32 + 255) // 256,),
                (256,),
                (src, out, src_off, dst_off[sel], lens[sel], np.int64(n), np.uint64(0) if table is None else table),
            )
    return out, dst_off


def _cut(sizes, chunk_size: int, pairs: bool, final: bool) -> int | None:
    """Records (or pairs) in the next batch: bseq_read stops at chunk_size bases and an even read count."""
    import cupy as cp

    if not sizes.size:
        return 0 if final else None
    csum = cp.cumsum(sizes)
    i = int(cp.searchsorted(csum, chunk_size))  # first record where the batch reaches chunk_size
    if not pairs and i < sizes.size and i % 2 == 0:
        i += 1  # an even number of reads
    if i < sizes.size:
        return i + 1
    return int(sizes.size) if final else None


def read_batches(
    path: str | Path, path2: str | Path | None = None, chunk_size: int = 10_000_000, chunk_bytes: int = CHUNK_BYTES
) -> Iterator[ReadBatch]:
    """Yield the batches of bwa mem from one FASTQ file, or two for pairs."""
    import cupy as cp

    table = cp.asarray(NT4)
    streams = [_records(path, chunk_bytes)] + ([_records(path2, chunk_bytes)] if path2 else [])
    pending = [_Records.empty() for _ in streams]
    done = [False] * len(streams)
    first_id = 0
    pairs = path2 is not None
    while True:
        m = min(len(p) for p in pending)
        sizes = pending[0].seq_len[:m].astype(cp.int64)
        if pairs:
            sizes = sizes + pending[1].seq_len[:m]
        n = _cut(sizes, chunk_size, pairs, final=all(done))
        if n is None:  # not enough records yet: read on in the shortest stream(s)
            for s in range(len(streams)):
                if len(pending[s]) == m and not done[s]:
                    nxt = next(streams[s], None)
                    if nxt is None:
                        done[s] = True
                    else:
                        pending[s] = pending[s].extend(nxt)
            if pairs and all(done) and len(pending[0]) != len(pending[1]):
                raise ValueError(f"{path} and {path2} have different numbers of reads")
            continue
        if n == 0:
            return
        heads = [p.head(n) for p in pending]
        pending = [p.tail(n) for p in pending]
        k = len(heads)
        # read j of stream s goes to row j * k + s: mates alternate
        lens = cp.empty(n * k, cp.int32)
        nlens = cp.empty(n * k, cp.int32)
        sels = []
        for s, h in enumerate(heads):
            lens[s::k] = h.seq_len
            nlens[s::k] = h.name_len
            sels.append(cp.arange(s, n * k, k, dtype=cp.int64))
        codes, offsets = _gather([(h.data, h.seq_off, sel) for h, sel in zip(heads, sels, strict=True)], lens, table)
        quals, _ = _gather([(h.data, h.qual_off, sel) for h, sel in zip(heads, sels, strict=True)], lens)
        names, name_offsets = _gather([(h.data, h.name_off, sel) for h, sel in zip(heads, sels, strict=True)], nlens)
        yield ReadBatch(codes, quals, offsets, lens, names, name_offsets, nlens, first_id)
        first_id += n * k


def _concat(batches: list[ReadBatch]) -> ReadBatch:
    import cupy as cp

    if len(batches) == 1:
        b = batches[0]
        b.bwa_batches = np.array([0, len(b)], dtype=np.int64)
        return b
    code_base = np.cumsum([0] + [int(b.codes.shape[0]) for b in batches[:-1]])
    name_base = np.cumsum([0] + [int(b.names.shape[0]) for b in batches[:-1]])
    starts = np.cumsum([0] + [len(b) for b in batches])
    return ReadBatch(
        codes=cp.concatenate([b.codes for b in batches]),
        quals=cp.concatenate([b.quals for b in batches]),
        offsets=cp.concatenate([b.offsets + int(o) for b, o in zip(batches, code_base, strict=True)]),
        lengths=cp.concatenate([b.lengths for b in batches]),
        names=cp.concatenate([b.names for b in batches]),
        name_offsets=cp.concatenate([b.name_offsets + int(o) for b, o in zip(batches, name_base, strict=True)]),
        name_lengths=cp.concatenate([b.name_lengths for b in batches]),
        first_id=batches[0].first_id,
        bwa_batches=starts.astype(np.int64),
    )


def read_groups(
    path: str | Path,
    path2: str | Path | None = None,
    chunk_size: int = 10_000_000,
    group_bases: int = 100_000_000,
    chunk_bytes: int = CHUNK_BYTES,
) -> Iterator[ReadBatch]:
    """Yield bwa batches grouped to about ``group_bases`` bases, to fill the GPU.

    The per-read stages run on a whole group; ``bwa_batches`` keeps the bwa
    batches apart for the stages that work per bwa batch (insert sizes).
    """
    group, size = [], 0
    for b in read_batches(path, path2, chunk_size, chunk_bytes):
        group.append(b)
        size += int(b.codes.shape[0])
        if size >= group_bases:
            yield _concat(group)
            group, size = [], 0
    if group:
        yield _concat(group)
