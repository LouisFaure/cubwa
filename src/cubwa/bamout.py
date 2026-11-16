"""The BAM file: BGZF blocks compressed on the GPU, in a thread of their own.

:class:`BamWriter` takes the BAM bytes of each group (cupy uint8) and returns
at once. A host thread compresses them on a CUDA stream of its own while the
GPU aligns the next group, and writes the blocks through a page-locked
buffer. Deflate is the nvCOMP code of cubam; the CRC32 of each block is
computed here with a warp per block (32 slices joined as ``crc32_combine``).
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np

PIECE_BYTES = 64 << 20  # data compressed at a time: nvCOMP takes about 10 times that in buffers

_SOURCE = r"""
#define POLY 0xedb88320u

__device__ unsigned multmodp(unsigned a, unsigned b) {  // a * b mod p, as zlib (reflected)
    unsigned m = 1u << 31, p = 0;
    for (;;) {
        if (a & m) {
            p ^= b;
            if ((a & (m - 1)) == 0) break;
        }
        m >>= 1;
        b = b & 1 ? (b >> 1) ^ POLY : b >> 1;
    }
    return p;
}

__device__ unsigned x8nmodp(const unsigned* x2n, long long n) {  // x^(8n) mod p
    unsigned p = 1u << 31;
    for (int k = 3; n; n >>= 1, ++k)
        if (n & 1) p = multmodp(x2n[k & 31], p);
    return p;
}

// CRC32 (zlib) of the spans data[off[i] : off[i] + len[i]], one warp per span: each lane takes a slice
extern "C" __global__ void crc32_spans_warp(const unsigned char* data, const long long* off, const long long* len,
                                            long long n, unsigned* out) {
    __shared__ unsigned table[256], x2n[32];
    for (int k = threadIdx.x; k < 256; k += blockDim.x) {
        unsigned c = k;
        for (int j = 0; j < 8; ++j) c = c & 1 ? POLY ^ (c >> 1) : c >> 1;
        table[k] = c;
    }
    if (threadIdx.x == 0) {
        unsigned p = 1u << 30;  // x^1
        x2n[0] = p;
        for (int k = 1; k < 32; ++k) x2n[k] = p = multmodp(p, p);
    }
    __syncthreads();
    long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (w >= n) return;
    long long L = len[w], s = (L + 31) >> 5;
    long long b = lane * s < L ? lane * s : L, e = b + s < L ? b + s : L;
    const unsigned char* p = data + off[w];
    unsigned c = 0xffffffffu;
    for (long long k = b; k < e; ++k) c = table[(c ^ p[k]) & 255] ^ (c >> 8);
    c ^= 0xffffffffu;
    if (e == b) c = 0;
    long long l = e - b;
    for (int d = 1; d < 32; d <<= 1) {  // crc(A B) = multmodp(x^(8|B|), crc(A)) ^ crc(B)
        unsigned c2 = __shfl_down_sync(0xffffffffu, c, d);
        long long l2 = __shfl_down_sync(0xffffffffu, l, d);
        if ((lane & (2 * d - 1)) == 0 && lane + d < 32) {
            c = multmodp(x8nmodp(x2n, l2), c) ^ c2;
            l += l2;
        }
    }
    if (lane == 0) out[w] = c;
}
"""

_module = None


def _crc32_spans(data, off, size):
    """CRC32 (as ``zlib.crc32``) of ``data[off[i] : off[i] + size[i]]``, one uint32 per span."""
    import cupy as cp

    global _module
    if _module is None:
        _module = cp.RawModule(code=_SOURCE)
    n = int(size.size)
    out = cp.empty(n, cp.uint32)
    if n:
        _module.get_function("crc32_spans_warp")(((n * 32 + 255) // 256,), (256,), (data, off, size, np.int64(n), out))
    return out


def bgzf_blocks(data, level: int):
    """``data`` (cupy uint8) as BGZF blocks of ``BLOCK_DATA`` bytes, without the EOF block (cupy uint8)."""
    import cupy as cp
    from cubam._kernels import launch
    from cubam.bgzf import BLOCK_DATA, _deflate_spans

    n = int(data.size)
    if not n:
        return cp.empty(0, cp.uint8)
    off = cp.arange(0, n, BLOCK_DATA, dtype=cp.int64)
    isize = cp.minimum(off + BLOCK_DATA, n) - off
    comp, comp_off, csize = _deflate_spans(data, off, isize, level)
    crc = _crc32_spans(data, off, isize)
    stored = (csize + 26 > 1 << 16).astype(cp.uint8)
    bsize = 26 + cp.where(stored.astype(cp.bool_), isize + 5, csize)
    out_off = cp.cumsum(bsize) - bsize
    out = cp.empty(int(out_off[-1] + bsize[-1]), cp.uint8)
    m = int(off.size)
    args = (comp, comp_off, csize, data, off, isize, stored, crc, out_off, np.int64(m), out)
    launch("bgzf_frame", m, *args, threads_per_item=32)
    return out


class BamWriter:
    """A BGZF file written from data on the GPU by a thread of its own.

    :meth:`write` queues bytes (cupy uint8, or bytes) and returns; the thread
    waits for the work that made them on the caller's stream, then compresses
    and writes them in order. :meth:`close` writes the rest and the EOF block,
    and raises what failed in the thread. When an error leaves the ``with``
    block, the EOF block is left out: the file then reads as truncated
    (``samtools quickcheck`` fails on it), not as a whole BAM file.

    :meth:`write` first waits until the bytes written before are compressed:
    the GPU holds those of two groups at most (one compressed while the next
    is aligned), not one more waiting in the queue.
    """

    def __init__(self, path: str | Path, level: int = 2):
        import cupy as cp

        self.level = level
        self._fh = open(Path(path), "wb")  # noqa: SIM115  (closed in close())
        self._stream = cp.cuda.Stream(non_blocking=True)
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._err: BaseException | None = None
        self._pend = None  # the bytes of an incomplete block
        self._host = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def write(self, data) -> None:
        import cupy as cp

        if self._err is not None:
            raise self._err
        if isinstance(data, (bytes, bytearray, memoryview)):
            data = cp.asarray(np.frombuffer(bytes(data), np.uint8))
        if data.size:
            ev = cp.cuda.get_current_stream().record()
            self._q.join()
            if self._err is not None:
                raise self._err
            self._q.put((data, ev))

    def _run(self) -> None:
        item = ()
        try:
            with self._stream:
                while True:
                    item = self._q.get()
                    try:
                        if item is None:
                            if self._pend is not None:
                                self._out(bgzf_blocks(self._pend, self.level))
                            break
                        self._stream.wait_event(item[1])
                        self._feed(item[0])
                        item = ()  # the bytes can go now, not when the next ones come
                    finally:
                        self._q.task_done()
        except BaseException as e:  # noqa: BLE001 - raised in the caller
            self._err = e
            while item is not None:  # take what the caller still queues, up to close()
                item = self._q.get()
                self._q.task_done()

    def _feed(self, data) -> None:
        import cupy as cp
        from cubam.bgzf import BLOCK_DATA

        pos, n = 0, int(data.size)
        if self._pend is not None:
            pos = min(BLOCK_DATA - int(self._pend.size), n)
            head = cp.concatenate([self._pend, data[:pos]])
            self._pend = None
            if head.size < BLOCK_DATA:
                self._pend = head
                return
            self._out(bgzf_blocks(head, self.level))
        end = pos + (n - pos) // BLOCK_DATA * BLOCK_DATA
        step = PIECE_BYTES // BLOCK_DATA * BLOCK_DATA
        for k in range(pos, end, step):
            self._out(bgzf_blocks(data[k : min(k + step, end)], self.level))
        if end < n:
            self._pend = data[end:].copy()

    def _out(self, blocks) -> None:
        """Copy the blocks to the host through the page-locked buffer and write them."""
        import cupy as cp

        n = int(blocks.size)
        if self._host is None or self._host.size < n:
            mem = cp.cuda.alloc_pinned_memory(max(n, PIECE_BYTES))
            self._host = np.frombuffer(mem, np.uint8, mem.size())
        blocks.data.copy_to_host_async(self._host.ctypes.data, n, self._stream)
        self._stream.synchronize()
        self._fh.write(memoryview(self._host)[:n])

    def close(self, complete: bool = True) -> None:
        """Write the rest, then the EOF block unless ``complete`` is false (the caller failed)."""
        from cubam.bgzf import EOF_BLOCK

        if self._fh.closed:
            return
        try:
            self._q.put(None)
            self._thread.join()
            if not complete:
                return  # the caller's error is the one to raise
            if self._err is not None:
                raise self._err
            self._fh.write(EOF_BLOCK)
        finally:
            self._fh.close()

    def __enter__(self) -> BamWriter:
        return self

    def __exit__(self, exc_type, *exc) -> None:
        self.close(complete=exc_type is None)
