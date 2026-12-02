"""Read gzipped FASTQ in the batches of bwa mem, parsed on the GPU.

A process of its own inflates each file in large chunks (ISA-L when available,
else zlib), ahead of the GPU. The GPU finds the lines, splits the records and
encodes the bases with ``nst_nt4_table`` of bwa (A C G T as 0 to 3, other
bytes as 4, '-' as 5). Batches are cut where ``bseq_read`` (bwa.c) cuts them:
once a batch holds at least ``chunk_size`` bases and an even number of reads.
With two files, mates alternate in the batch (read 1, read 2, ...).

Only 4-line FASTQ records are read, as written by Illumina software and the
SRA Toolkit. The input may be a pipe, standard input ("-"), or an http, https
or ftp URL, downloaded as it is read; gzip is told from its first bytes, not
from the file name.
"""

from __future__ import annotations

import contextlib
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
    # optional barcode FASTQ (e.g. 10x scATAC R2): one entry per pair (PE) or per read (SE)
    bc_codes: object = None  # cupy uint8
    bc_quals: object = None  # cupy uint8
    bc_offsets: object = None  # cupy int64
    bc_lengths: object = None  # cupy int32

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


class _Inflater:
    """Inflated chunks of a file, from a process (``_inflate.py``) that runs ahead of the GPU.

    The chunks land in slots of a shared file (in /dev/shm) that is page-locked for CUDA, so they
    reach the GPU at full speed. :meth:`start` launches the process; iterating
    uploads each chunk to the GPU.
    """

    def __init__(self, path: str | Path, chunk_bytes: int, n_slots: int = 4):
        self.path, self.chunk_bytes, self.n_slots = str(path), chunk_bytes, n_slots
        self.proc = None

    def __del__(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()

    def start(self) -> _Inflater:
        import mmap
        import os
        import stat
        import subprocess
        import sys
        import tempfile

        if self.proc is not None:
            return self
        # A URL is downloaded by the process; anything else is opened here and handed to it, as a pipe such
        # as <(fasterq-dump ...) is a descriptor of this process
        url = self.path.startswith(("http://", "https://", "ftp://"))
        fd_in = -1
        if not url:
            fd_in = os.dup(sys.stdin.fileno()) if self.path == "-" else os.open(self.path, os.O_RDONLY)
            if stat.S_ISDIR(os.fstat(fd_in).st_mode):
                os.close(fd_in)
                raise IsADirectoryError(self.path)
        size = self.n_slots * self.chunk_bytes
        shm = "/dev/shm" if os.path.isdir("/dev/shm") else None
        with tempfile.TemporaryFile(dir=shm) as f:  # unlinked: gone once both processes close it
            fd = f.fileno()
            os.ftruncate(fd, size)
            self.mm = mmap.mmap(fd, size)
            script = str(Path(__file__).with_name("_inflate.py"))
            source = self.path if url else str(fd_in)
            args = [sys.executable, script, source, str(fd), str(self.n_slots), str(self.chunk_bytes)]
            try:
                self.proc = subprocess.Popen(
                    args,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    pass_fds=(fd,) if url else (fd, fd_in),
                    text=True,
                )
            finally:
                if not url:
                    os.close(fd_in)
        self.host = np.frombuffer(self.mm, np.uint8)
        self.pinned = False
        return self

    def _pin(self) -> None:
        import cupy as cp

        try:
            cp.cuda.runtime.hostRegister(self.host.ctypes.data, self.host.size, 0)
            self.pinned = True
        except cp.cuda.runtime.CUDARuntimeError:
            pass

    def __iter__(self) -> Iterator:
        import cupy as cp

        self.start()
        self._pin()
        try:
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    self.proc.wait()
                    raise RuntimeError(f"reading {self.path} failed:\n{self.proc.stderr.read()}")
                slot, n = (int(x) for x in line.split())
                if slot < 0:
                    return
                o = slot * self.chunk_bytes
                d = cp.empty(n, cp.uint8)
                d.data.copy_from_host(self.host[o:].ctypes.data, n)
                with contextlib.suppress(BrokenPipeError):  # raised once the process is done: no matter
                    self.proc.stdin.write(f"{slot}\n")
                    self.proc.stdin.flush()
                yield d
        finally:
            self.close()

    def close(self) -> None:
        import cupy as cp

        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        for f in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            with contextlib.suppress(BrokenPipeError):
                f.close()
        self.proc = None
        if self.pinned:
            cp.cuda.runtime.hostUnregister(self.host.ctypes.data)
        del self.host
        self.mm.close()


def _parse(d):
    """Parse the whole records of d (cupy uint8) on the GPU; return them and the bytes after them."""
    import cupy as cp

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
    return _Records(d[:end], start, name_off, name_len, seq_off, seq_len, qual_off), d[end:]


def _blank(d) -> bool:
    import cupy as cp

    return not bool(cp.any((d != 32) & ((d < 9) | (d > 13)))) if d.size else True


def _records(source: _Inflater) -> Iterator[_Records]:
    import cupy as cp

    tail = cp.empty(0, cp.uint8)
    for chunk in source:
        recs, tail = _parse(cp.concatenate([tail, chunk]) if tail.size else chunk)
        if len(recs):
            yield recs
    if not _blank(tail):
        if int(tail[-1]) != 10:
            tail = cp.concatenate([tail, cp.full(1, 10, cp.uint8)])
        recs, rest = _parse(tail)
        if not _blank(rest):
            raise ValueError(f"{source.path} ends in an incomplete FASTQ record")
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


def _check_mates(b: ReadBatch, path) -> None:
    """Interleaved pairs: reads 2k and 2k + 1 have the same name, as bwa -p pairs them (bseq_classify)."""
    import cupy as cp

    n = len(b)
    if n % 2:
        raise ValueError(f"{path} ends in a read without its mate: interleaved files must hold pairs only")
    l1, l2 = b.name_lengths[0::2], b.name_lengths[1::2]
    same = l1 == l2
    ln = cp.where(same, l1, 0).astype(cp.int64)
    ends = cp.cumsum(ln)
    total = int(ends[-1]) if n else 0
    if total:
        idx = cp.arange(total, dtype=cp.int64)
        pair = cp.searchsorted(ends, idx, side="right")
        j = idx - (ends - ln)[pair]
        diff = b.names[b.name_offsets[0::2][pair] + j] != b.names[b.name_offsets[1::2][pair] + j]
        same[pair[diff]] = False
    bad = cp.flatnonzero(~same)
    if bad.size:
        k = 2 * int(bad[0])
        raise ValueError(
            f"{path}: reads {b.first_id + k + 1} and {b.first_id + k + 2} have different names "
            f"({b.name(k).decode()!r}, {b.name(k + 1).decode()!r}). Interleaved files must hold pairs only, "
            "mates side by side: single reads among them are not supported yet."
        )


def read_batches(
    path: str | Path,
    path2: str | Path | None = None,
    chunk_size: int = 10_000_000,
    chunk_bytes: int = CHUNK_BYTES,
    sources: list[_Inflater] | None = None,
    interleaved: bool = False,
    barcode_path: str | Path | None = None,
) -> Iterator[ReadBatch]:
    """Yield the batches of bwa mem from one FASTQ file, or two for pairs.

    ``sources``: the readers of the files, already started (see :func:`read_groups`).
    ``interleaved``: the one file holds pairs, mates side by side with the same name (bwa -p). The batches are
    those of a single file, and their reads alternate as they do with two files.
    ``barcode_path``: optional FASTQ holding one barcode read per read (single-end) or per pair (paired-end),
    read in lockstep without changing ``-K`` batch boundaries.
    """
    import cupy as cp

    if interleaved and barcode_path is not None:
        raise ValueError("interleaved pairs (-p) cannot be combined with a separate barcode FASTQ")
    table = cp.asarray(NT4)
    pairs = path2 is not None
    has_bc = barcode_path is not None
    paths = [path, *([path2] if pairs else []), *([barcode_path] if has_bc else [])]
    if sources is None:
        sources = [_Inflater(p, chunk_bytes) for p in paths]
    streams = [_records(src) for src in sources]
    pending = [_Records.empty() for _ in streams]
    done = [False] * len(streams)
    first_id = 0
    k = 2 if pairs else 1
    while True:
        m = min(len(p) for p in pending)
        sizes = pending[0].seq_len[:m].astype(cp.int64)
        if pairs:
            sizes = sizes + pending[1].seq_len[:m]
        n = _cut(sizes, chunk_size, pairs, final=all(done))
        if n is None:  # not enough records yet: read on in the shortest stream(s)
            progressed = False
            for s in range(len(streams)):
                if len(pending[s]) == m and not done[s]:
                    nxt = next(streams[s], None)
                    if nxt is None:
                        done[s] = True
                    else:
                        pending[s] = pending[s].extend(nxt)
                    progressed = True
            if not progressed:
                for s in range(len(streams)):
                    if not done[s]:
                        nxt = next(streams[s], None)
                        if nxt is None:
                            done[s] = True
                        else:
                            pending[s] = pending[s].extend(nxt)
            if any(done):
                for s in range(len(streams)):
                    if done[s] and any(len(pending[t]) > len(pending[s]) for t in range(len(streams))):
                        if pairs and len(pending[0]) != len(pending[1]):
                            raise ValueError(f"{path} and {path2} have different numbers of reads")
                        raise ValueError(f"{path} and {barcode_path} have different numbers of reads")
            if all(done):
                if pairs and len(pending[0]) != len(pending[1]):
                    raise ValueError(f"{path} and {path2} have different numbers of reads")
                if has_bc and len(pending[0]) != len(pending[k]):
                    raise ValueError(f"{path} and {barcode_path} have different numbers of reads")
            continue
        if n == 0:
            return
        heads = [p.head(n) for p in pending]
        pending = [p.tail(n) for p in pending]
        rheads = heads[:k]
        # read j of stream s goes to row j * k + s: mates alternate
        lens = cp.empty(n * k, cp.int32)
        nlens = cp.empty(n * k, cp.int32)
        sels = []
        for s, h in enumerate(rheads):
            lens[s::k] = h.seq_len
            nlens[s::k] = h.name_len
            sels.append(cp.arange(s, n * k, k, dtype=cp.int64))
        codes, offsets = _gather([(h.data, h.seq_off, sel) for h, sel in zip(rheads, sels, strict=True)], lens, table)
        quals, _ = _gather([(h.data, h.qual_off, sel) for h, sel in zip(rheads, sels, strict=True)], lens)
        names, name_offsets = _gather([(h.data, h.name_off, sel) for h, sel in zip(rheads, sels, strict=True)], nlens)
        bc_codes = bc_quals = bc_offsets = bc_lengths = None
        if has_bc:
            bh = heads[k]
            bsel = cp.arange(n, dtype=cp.int64)
            bc_lengths = bh.seq_len.copy()
            bc_codes, bc_offsets = _gather([(bh.data, bh.seq_off, bsel)], bc_lengths, table)
            bc_quals, _ = _gather([(bh.data, bh.qual_off, bsel)], bc_lengths)
        batch = ReadBatch(
            codes, quals, offsets, lens, names, name_offsets, nlens, first_id,
            bc_codes=bc_codes, bc_quals=bc_quals, bc_offsets=bc_offsets, bc_lengths=bc_lengths,
        )
        if interleaved:
            _check_mates(batch, path)
        yield batch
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
    bc_codes = bc_quals = bc_offsets = bc_lengths = None
    if batches[0].bc_codes is not None:
        bc_base = np.cumsum([0] + [int(b.bc_codes.shape[0]) for b in batches[:-1]])
        bc_codes = cp.concatenate([b.bc_codes for b in batches])
        bc_quals = cp.concatenate([b.bc_quals for b in batches])
        bc_offsets = cp.concatenate([b.bc_offsets + int(o) for b, o in zip(batches, bc_base, strict=True)])
        bc_lengths = cp.concatenate([b.bc_lengths for b in batches])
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
        bc_codes=bc_codes,
        bc_quals=bc_quals,
        bc_offsets=bc_offsets,
        bc_lengths=bc_lengths,
    )


def read_groups(
    path: str | Path,
    path2: str | Path | None = None,
    chunk_size: int = 10_000_000,
    group_bases: int = 100_000_000,
    chunk_bytes: int = CHUNK_BYTES,
    interleaved: bool = False,
    barcode_path: str | Path | None = None,
) -> Iterator[ReadBatch]:
    """Yield bwa batches grouped to about ``group_bases`` bases, to fill the GPU.

    The per-read stages run on a whole group; ``bwa_batches`` keeps the bwa
    batches apart for the stages that work per bwa batch (insert sizes). The
    files start to be inflated when this is called, before the first group is
    asked for.
    """
    if interleaved and barcode_path is not None:
        raise ValueError("interleaved pairs (-p) cannot be combined with a separate barcode FASTQ")
    paths = [path, *([path2] if path2 is not None else []), *([barcode_path] if barcode_path is not None else [])]
    sources = [_Inflater(p, chunk_bytes).start() for p in paths]
    return _groups(
        read_batches(path, path2, chunk_size, chunk_bytes, sources, interleaved, barcode_path=barcode_path),
        group_bases,
    )


def _groups(batches: Iterator[ReadBatch], group_bases: int) -> Iterator[ReadBatch]:
    group, size = [], 0
    for b in batches:
        group.append(b)
        size += int(b.codes.shape[0])
        if size >= group_bases:
            yield _concat(group)
            group, size = [], 0
    if group:
        yield _concat(group)
