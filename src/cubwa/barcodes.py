"""Cell barcode matching and 1-mismatch correction on the GPU (10x scATAC / Multiome).

Matches each barcode read against an optional whitelist (plain or gzipped),
auto-detecting reverse-complement orientation and 24 bp Multiome spacer offsets
on the first batch when not specified explicitly. Multiple 1-mismatch candidates
are resolved using the global exact-match counts and base qualities (Cell Ranger /
STARsolo posterior threshold 0.975).
"""

from __future__ import annotations

import gzip
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

THREADS = 256
DETECT_CAP = 65_536
_POW10 = np.array([math.pow(10.0, -q / 10.0) for q in range(34)], dtype=np.float64)

_SOURCE = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

__device__ __forceinline__ long long bsearch_exact(u64 x, const u64* X, u64 N) {
    if (N == 0 || x < X[0] || x > X[N - 1]) return -1;
    u64 lo = 0, hi = N - 1;
    while (hi > lo + 1) {
        u64 mid = (lo + hi) >> 1;
        if (X[mid] >= x) hi = mid;
        else lo = mid;
    }
    if (X[hi] == x) return (long long)hi;
    if (X[lo] == x) return (long long)lo;
    return -1;
}

// Count exact whitelist matches for a candidate (rc, offset) layout on the first n reads.
extern "C" __global__ void count_exact_bc(int n, const u8* codes, const long long* offsets, const int* lengths,
                                          const u64* wl, u64 nwl, int offset, int cb_len, int rc,
                                          unsigned long long* hits) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    if (lengths[t] < offset + cb_len) return;
    const u8* s = codes + offsets[t] + offset;
    u64 val = 0;
    for (int i = 0; i < cb_len; ++i) {
        u8 c = s[rc ? (cb_len - 1 - i) : i];
        if (c > 3) return;
        if (rc) c = 3 - c;
        val = (val << 2) | (u64)c;
    }
    if (bsearch_exact(val, wl, nwl) >= 0) atomicAdd(hits, 1ULL);
}

// Match n barcode reads against sorted whitelist wl[0..nwl) (or pack raw ACGT when nwl == 0).
// Outputs:
//   match[t]: -1 unmatched, 0 exact, 1 single 1MM match, >1 number of 1MM candidates in mcb/mq
//   cb[t]:    whitelist index (match 0 or 1, nwl > 0) or packed 2-bit barcode (nwl == 0)
//   mcb/mq:   row t holds up to 3 * cb_len candidates when match[t] > 1
//   exact[i]: incremented atomically for exact whitelist matches
//   stats:    [0]=exact, [1]=one_mm, [2]=multi_mm, [3]=no_match, [4]=bad_n_or_len
extern "C" __global__ void match_barcodes(int n, const u8* codes, const long long* offsets, const int* lengths,
                                          const u8* quals, const u64* wl, u64 nwl, int offset, int cb_len, int rc,
                                          int* match, long long* cb, int* mcb, u8* mq, u32* exact,
                                          unsigned long long* stats) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    match[t] = -1;
    cb[t] = -1;
    if (lengths[t] < offset + cb_len) {
        atomicAdd(&stats[4], 1ULL);
        return;
    }
    const u8* s = codes + offsets[t] + offset;
    const u8* q = quals + offsets[t] + offset;
    u64 val = 0;
    int pos_n = -1;
    for (int i = 0; i < cb_len; ++i) {
        u8 c = s[rc ? (cb_len - 1 - i) : i];
        if (c > 3) {
            if (pos_n >= 0) pos_n = -2;
            else if (pos_n == -1) pos_n = i;
            c = 0;
        } else if (rc) {
            c = 3 - c;
        }
        val = (val << 2) | (u64)c;
    }
    if (nwl == 0) {
        if (pos_n != -1) {
            atomicAdd(&stats[4], 1ULL);
            return;
        }
        cb[t] = (long long)val;
        match[t] = 0;
        atomicAdd(&stats[0], 1ULL);
        return;
    }
    if (pos_n == -2) {
        atomicAdd(&stats[4], 1ULL);
        return;
    }
    if (pos_n == -1) {
        long long idx = bsearch_exact(val, wl, nwl);
        if (idx >= 0) {
            atomicAdd(&exact[idx], 1u);
            cb[t] = idx;
            match[t] = 0;
            atomicAdd(&stats[0], 1ULL);
            return;
        }
    }
    int k3 = 3 * cb_len;
    int* mc = mcb + (long long)t * k3;
    u8* mqq = mq + (long long)t * k3;
    int nm = 0;
    long long last_idx = -1;
    if (pos_n >= 0) {
        int sh = 2 * (cb_len - 1 - pos_n);
        u8 qn = q[rc ? (cb_len - 1 - pos_n) : pos_n];
        for (u64 jj = 0; jj < 4; ++jj) {
            long long i1 = bsearch_exact(val ^ (jj << sh), wl, nwl);
            if (i1 >= 0) {
                last_idx = i1;
                if (nm < k3) {
                    mc[nm] = (int)i1;
                    mqq[nm] = qn;
                }
                ++nm;
            }
        }
    } else {
        for (int ii = 0; ii < cb_len; ++ii) {
            u8 qb = q[rc ? ii : (cb_len - 1 - ii)];
            for (u64 jj = 1; jj < 4; ++jj) {
                long long i1 = bsearch_exact(val ^ (jj << (2 * ii)), wl, nwl);
                if (i1 >= 0) {
                    last_idx = i1;
                    mc[nm] = (int)i1;
                    mqq[nm] = qb;
                    ++nm;
                }
            }
        }
    }
    if (nm == 0) {
        atomicAdd(&stats[3], 1ULL);
        return;
    }
    cb[t] = last_idx;
    match[t] = nm;
    atomicAdd(&stats[nm == 1 ? 1 : 2], 1ULL);
}
"""

_module = None


def _kernel(name: str):
    global _module
    import cupy as cp

    if _module is None:
        _module = cp.RawModule(code=_SOURCE, options=("-std=c++14",))
    return _module.get_function(name)


def load_whitelist(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a barcode whitelist (plain or gzipped, one barcode per line).

    Returns ``(sorted_unique_uint64, cb_len)``.
    """
    path = Path(path)
    with open(path, "rb") as fh:
        gz = fh.read(2) == b"\x1f\x8b"
    if gz:
        try:
            from isal import igzip

            with igzip.open(path, "rb") as fh:
                data = fh.read()
        except ImportError:
            with gzip.open(path, "rb") as fh:
                data = fh.read()
    else:
        data = path.read_bytes()

    words = data.split()
    if not words:
        raise ValueError(f"barcode whitelist {path} is empty")
    cb_len = len(words[0])
    if cb_len < 1 or cb_len > 31:
        raise ValueError(f"barcode whitelist {path}: barcode length {cb_len} must be between 1 and 31")
    if any(len(w) != cb_len for w in words):
        raise ValueError(f"barcode whitelist {path}: barcodes do not all have length {cb_len}")

    raw = np.frombuffer(b"".join(words), dtype=np.uint8).reshape(len(words), cb_len)
    lut = np.full(256, 4, dtype=np.uint64)
    for i, c in enumerate(b"ACGT"):
        lut[c] = i
        lut[c + 32] = i
    codes = lut[raw]
    keep = (codes < 4).all(axis=1)
    v = np.zeros(int(keep.sum()), dtype=np.uint64)
    if v.size:
        c = codes[keep]
        for i in range(cb_len):
            v = (v << np.uint64(2)) | c[:, i]
        v = np.unique(v)
    return v, cb_len


def decode_barcodes(values: np.ndarray, cb_len: int, suffix: str = "") -> list[str]:
    """Decode packed 2-bit uint64 barcodes into ACGT strings (with optional suffix)."""
    if not values.size:
        return []
    codes = np.empty((values.size, cb_len), dtype=np.uint8)
    v = values.astype(np.uint64, copy=True)
    for i in range(cb_len - 1, -1, -1):
        codes[:, i] = (v & np.uint64(3)).astype(np.uint8)
        v >>= np.uint64(2)
    chars = np.frombuffer(b"ACGT", dtype=np.uint8)[codes]
    out = [x.decode() for x in chars.view(f"S{cb_len}").ravel()]
    return [x + suffix for x in out] if suffix else out


def resolve_multi(
    cbs: np.ndarray,
    qs: np.ndarray,
    nm: np.ndarray,
    exact_cnt: np.ndarray,
    min_posterior: float = 0.975,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve reads with several 1MM whitelist matches by posterior ``exact_cnt * 10^(-q/10)``."""
    n, k3 = cbs.shape
    ptot = np.zeros(n, dtype=np.float32)
    pmax = np.zeros(n, dtype=np.float32)
    best = np.zeros(n, dtype=np.int64)
    for j in range(k3):
        valid = j < nm
        c = np.where(valid, cbs[:, j], 0)
        e = np.where(valid, exact_cnt[c], 0)
        ok = valid & (e > 0)
        qin = np.clip(qs[:, j].astype(np.int64) - 33, 0, 33)
        pin = (e * _POW10[qin]).astype(np.float32)
        ptot = np.where(ok, ptot + pin, ptot).astype(np.float32)
        up = ok & (pin > pmax)
        best = np.where(up, c, best)
        pmax = np.where(up, pin, pmax)
    accept = (ptot > 0) & (pmax >= np.float32(min_posterior) * ptot)
    return best, accept


@dataclass
class BatchBarcodes:
    """Barcode match results for one GPU group (one entry per pair in PE mode, or per read in SE mode)."""

    match: object  # cupy int32: -1 none, 0 exact, 1 single 1MM, >1 multi 1MM
    cb: object  # cupy int64: whitelist index (match 0/1) or packed u64 barcode (no whitelist)
    mm_rows: np.ndarray  # host int32: positions where match > 1
    mcb: np.ndarray | None  # host int32[m, w]: candidate whitelist indices
    mq: np.ndarray | None  # host uint8[m, w]: candidate base qualities
    nm: np.ndarray | None  # host int32[m]: candidate count per multi-1MM read


class BarcodeMatcher:
    """GPU whitelist matcher with RC/offset auto-detection and global 1MM resolution."""

    def __init__(
        self,
        whitelist: str | Path | None = None,
        *,
        rc: bool | None = None,
        offset: int | None = None,
        cb_len: int | None = None,
        suffix: str = "",
    ):
        import cupy as cp

        self.suffix = suffix
        self.rc = rc
        self.offset = offset
        self.wl_yes = whitelist is not None
        if self.wl_yes:
            wl, wl_len = load_whitelist(whitelist)
            if cb_len is not None and cb_len != wl_len:
                raise ValueError(f"barcode length {cb_len} does not match whitelist length {wl_len}")
            self.wl = wl
            self.cb_len = wl_len
            self.d_wl = cp.asarray(wl if wl.size else np.zeros(1, np.uint64))
            self.exact = cp.zeros(max(wl.size, 1), dtype=cp.uint32)
        else:
            self.wl = np.zeros(0, dtype=np.uint64)
            self.cb_len = cb_len
            self.d_wl = cp.zeros(1, dtype=cp.uint64)
            self.exact = cp.zeros(1, dtype=cp.uint32)
        self.stats = cp.zeros(5, dtype=cp.uint64)
        self._detected = False

    def _ensure_layout(self, codes, offsets, lengths) -> None:
        import cupy as cp

        if self._detected or not int(lengths.size):
            return
        min_len = int(lengths.min())
        if not self.wl_yes:
            if self.rc is None:
                self.rc = False
            if self.offset is None:
                self.offset = 0
            if self.cb_len is None:
                self.cb_len = min_len - self.offset
            if self.cb_len < 1 or self.cb_len > 31:
                raise ValueError(f"inferred barcode length {self.cb_len} must be between 1 and 31")
            if min_len < self.offset + self.cb_len:
                raise ValueError(
                    f"barcode read length {min_len} is shorter than offset ({self.offset}) + length ({self.cb_len})"
                )
            self._detected = True
            return

        if min_len < self.cb_len:
            raise ValueError(f"barcode read length {min_len} is shorter than whitelist length {self.cb_len}")
        if self.offset is not None and min_len < self.offset + self.cb_len:
            raise ValueError(
                f"barcode read length {min_len} is shorter than offset ({self.offset}) + whitelist ({self.cb_len})"
            )

        cand_rc = [self.rc] if self.rc is not None else [False, True]
        if self.offset is not None:
            cand_off = [self.offset]
        elif min_len == self.cb_len:
            cand_off = [0]
        else:
            # 24 bp 10x Multiome ATAC R2 has an 8 bp spacer before the 16 bp barcode; test both ends
            cand_off = [0, min_len - self.cb_len]

        if len(cand_rc) == 1 and len(cand_off) == 1:
            self.rc, self.offset = cand_rc[0], cand_off[0]
            self._detected = True
            return

        m = min(int(lengths.size), DETECT_CAP)
        fn = _kernel("count_exact_bc")
        grid = ((m + THREADS - 1) // THREADS,)
        best_hits = -1
        best_pair = (cand_rc[0], cand_off[0])
        for off in cand_off:
            for r in cand_rc:
                hits = cp.zeros(1, dtype=cp.uint64)
                fn(
                    grid,
                    (THREADS,),
                    (
                        np.int32(m),
                        codes,
                        offsets,
                        lengths,
                        self.d_wl,
                        np.uint64(self.wl.size),
                        np.int32(off),
                        np.int32(self.cb_len),
                        np.int32(1 if r else 0),
                        hits,
                    ),
                )
                h = int(hits[0])
                if h > best_hits:
                    best_hits = h
                    best_pair = (r, off)
        self.rc, self.offset = best_pair
        self._detected = True

    def match_batch(self, codes, quals, offsets, lengths) -> BatchBarcodes:
        """Match a GPU batch of barcode reads and accumulate exact whitelist counts."""
        import cupy as cp

        self._ensure_layout(codes, offsets, lengths)
        n = int(lengths.size)
        if n == 0:
            return BatchBarcodes(
                cp.empty(0, cp.int32),
                cp.empty(0, cp.int64),
                np.empty(0, np.int32),
                None,
                None,
                None,
            )
        k3 = 3 * self.cb_len if self.wl_yes else 1
        match = cp.empty(n, dtype=cp.int32)
        cb = cp.empty(n, dtype=cp.int64)
        mcb = cp.empty(n * k3, dtype=cp.int32)
        mq = cp.empty(n * k3, dtype=cp.uint8)
        _kernel("match_barcodes")(
            ((n + THREADS - 1) // THREADS,),
            (THREADS,),
            (
                np.int32(n),
                codes,
                offsets,
                lengths,
                quals,
                self.d_wl,
                np.uint64(self.wl.size if self.wl_yes else 0),
                np.int32(self.offset),
                np.int32(self.cb_len),
                np.int32(1 if self.rc else 0),
                match,
                cb,
                mcb,
                mq,
                self.exact,
                self.stats,
            ),
        )
        mm_gpu = cp.flatnonzero(match > 1).astype(cp.int32)
        mm_rows = mm_gpu.get()
        if mm_rows.size:
            nm = match[mm_gpu].get()
            w = int(nm.max())
            mcb_h = mcb.reshape(n, k3)[mm_gpu, :w].get()
            mq_h = mq.reshape(n, k3)[mm_gpu, :w].get()
        else:
            mcb_h = mq_h = nm = None
        return BatchBarcodes(match=match, cb=cb, mm_rows=mm_rows, mcb=mcb_h, mq=mq_h, nm=nm)

    def resolve_batch_packed(self, bm: BatchBarcodes):
        """Resolve a batch's barcodes immediately into packed uint64 codes (or -1 if unmatched), on GPU.

        Uses exact counts accumulated so far for 1MM correction (used when streaming ``CB:Z:`` BAM tags).
        """
        import cupy as cp

        n = int(bm.match.size)
        if n == 0:
            return cp.empty(0, dtype=cp.int64)
        if not self.wl_yes:
            return cp.where(bm.match == 0, bm.cb, -1)
        idx = cp.full(n, -1, dtype=cp.int64)
        ex = bm.match == 0
        idx[ex] = bm.cb[ex]
        one = cp.flatnonzero(bm.match == 1)
        if one.size:
            w = bm.cb[one]
            idx[one] = cp.where(self.exact[w] > 0, w, -1)
        if bm.mm_rows.size:
            exact_cnt = self.exact.get()
            best, accept = resolve_multi(bm.mcb, bm.mq, bm.nm, exact_cnt)
            if accept.any():
                idx[cp.asarray(bm.mm_rows[accept])] = cp.asarray(best[accept])
        return cp.where(idx >= 0, self.d_wl[cp.maximum(idx, 0)].astype(cp.int64), -1)

    def exact_counts(self) -> np.ndarray:
        """Final exact-match counts per whitelist entry (host uint32)."""
        return self.exact.get()

    def summary(self) -> dict:
        s = self.stats.get()
        return {
            "rc": self.rc,
            "offset": self.offset,
            "cb_len": self.cb_len,
            "exact": int(s[0]),
            "one_mm": int(s[1]),
            "multi_mm": int(s[2]),
            "no_match": int(s[3]),
            "bad_n_or_len": int(s[4]),
        }
