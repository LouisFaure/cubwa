"""On-the-fly ATAC fragment calling on the GPU, matching Cell Ranger ARC / ``cubam fragments``.

Extracts candidate inward-facing (FR) read pairs directly from ``cubwa``'s
aligned pairs (where mates already sit side by side), applies Cell Ranger's
unclipped 5' Tn5 shifts (+4 / -5 bp) and quality/distance filters, resolves
1-mismatch cell barcodes globally, deduplicates with ``samtools markdup``'s
pair-score and read-name tie-break rules, and streams sorted ``fragments.tsv.gz``
(BGZF via ``cubam`` / nvCOMP) directly from the GPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bamout import BamWriter
from .barcodes import BarcodeMatcher, BatchBarcodes, resolve_multi
from .index import BwaIndex

THREADS = 256
MIN_MARKDUP_Q = 15  # samtools markdup quality sum threshold (Phred >= 15)
SLICE_ROWS = 4_000_000  # TSV rows formatted per GPU chunk

_SOURCE = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

struct Job {
    long long rb, re;
    int qb, qe, rid, truesc, w, score, sub, alt_sc, is_alt, flag, mapq, read, kind, rec;
};

__device__ __forceinline__ void read_cigar_ends(const u32* cg, int n_cigar, int& rlen, int& lclip, int& rclip) {
    rlen = 0;
    lclip = 0;
    rclip = 0;
    if (n_cigar <= 0) return;
    int seen = 0;
    for (int k = 0; k < n_cigar; ++k) {
        u32 v = cg[k];
        int op = (int)(v & 0xf);
        int len = (int)(v >> 4);
        bool clip = (op == 3 || op == 4);  // BWA internal CIGAR: 0=M, 1=I, 2=D, 3=S, 4=H
        if (!seen) {
            if (clip) { lclip += len; continue; }
            seen = 1;
        }
        if (op == 0 || op == 2) rlen += len;
    }
    for (int k = n_cigar - 1; k >= 0; --k) {
        u32 v = cg[k];
        int op = (int)(v & 0xf);
        if (op == 3 || op == 4) rclip += (int)(v >> 4);
        else break;
    }
}

__device__ __forceinline__ int read_qual_score(const u8* quals, long long off, int len, int min_q) {
    int s = 0;
    for (int k = 0; k < len; ++k) {
        int q = (int)quals[off + k] - 33;
        if (q >= min_q) s += q;
    }
    return s;
}

__device__ __forceinline__ void pack_name32(const u8* names, long long off, int len, u64 out[4]) {
    for (int w = 0; w < 4; ++w) {
        u64 x = 0;
        for (int k = 0; k < 8; ++k) {
            int j = w * 8 + k;
            x = (x << 8) | (u64)(j < len ? names[off + j] : 0);
        }
        out[w] = x;
    }
}

// Extract candidate FR fragment pairs directly from cubwa's paired alignments.
// Each pair p uses primary records t0 = jstart[2p], t1 = jstart[2p + 1].
// A pair is kept as a candidate when it has a matched/1MM barcode, both mates are mapped primary on the same
// kept contig, opposite strands, inward-facing (fwd5 <= rev5), fwd5 >= 0, and end - start >= min_length.
// When require_rep == 0, pairs that fail MAPQ / max_mate_dist / proper_pair are dropped immediately;
// when require_rep == 1, they are retained with pass_frag = 0 so they can compete for samtools markdup
// representative status.
extern "C" __global__ void extract_fragments(
    int n_pairs,
    const long long* jstart, const Job* jobs,
    const int* a_rid, const long long* a_pos, const int* a_rev, const int* a_ncig,
    const long long* cig_start, const u32* cigars,
    const u8* quals, const long long* seq_off, const int* seq_len,
    const u8* names, const long long* name_off, const int* name_len,
    const int* bc_match,
    const u8* keep_ref, const int* ref_len,
    int min_mapq, int shift0, int shift1, int max_dist, int req_proper, int min_len, int require_rep, int min_q,
    u8* out_keep, u8* out_pass, int* out_ref, int* out_fwd5, int* out_rev5, int* out_score,
    u64* out_w0, u64* out_w1, u64* out_w2, u64* out_w3) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    out_keep[p] = 0;
    if (bc_match[p] < 0) return;

    int r0 = 2 * p, r1 = 2 * p + 1;
    long long t0 = jstart[r0], t1 = jstart[r1];
    const Job& j0 = jobs[t0];
    const Job& j1 = jobs[t1];
    // primary records only (exclude secondary 0x100, supplementary 0x800, QC-fail 0x200)
    if ((j0.flag & 0xb00) || (j1.flag & 0xb00)) return;
    int rid0 = a_rid[t0], rid1 = a_rid[t1];
    if (rid0 < 0 || rid1 < 0 || rid0 != rid1) return;
    if (!keep_ref[rid0]) return;
    int rev0 = a_rev[t0], rev1 = a_rev[t1];
    if (rev0 == rev1) return;

    int rlen0, lc0, rc0, rlen1, lc1, rc1;
    read_cigar_ends(cigars + cig_start[t0], a_ncig[t0], rlen0, lc0, rc0);
    read_cigar_ends(cigars + cig_start[t1], a_ncig[t1], rlen1, lc1, rc1);
    long long p0 = a_pos[t0], p1 = a_pos[t1];
    long long five0 = rev0 ? (p0 + rlen0 + rc0) : (p0 - lc0);
    long long five1 = rev1 ? (p1 + rlen1 + rc1) : (p1 - lc1);
    long long fwd5 = rev0 ? five1 : five0;
    long long rev5 = rev0 ? five0 : five1;
    if (fwd5 < 0 || fwd5 > rev5) return;

    long long start = fwd5 + shift0;
    long long rlen_ctg = (long long)ref_len[rid0];
    long long end = rev5 + shift1;
    if (end > rlen_ctg) end = rlen_ctg;
    if (end - start < (long long)min_len) return;

    bool pass = (j0.mapq >= min_mapq) && (j1.mapq >= min_mapq);
    if (max_dist >= 0) {
        long long d = p0 >= p1 ? p0 - p1 : p1 - p0;
        if (d > (long long)max_dist) pass = false;
    }
    if (req_proper && !((j0.flag & 2) && (j1.flag & 2))) pass = false;

    if (!pass && !require_rep) return;

    out_keep[p] = 1;
    out_pass[p] = pass ? 1 : 0;
    out_ref[p] = rid0;
    out_fwd5[p] = (int)fwd5;
    out_rev5[p] = (int)rev5;
    if (require_rep) {
        int sc = read_qual_score(quals, seq_off[r0], seq_len[r0], min_q)
               + read_qual_score(quals, seq_off[r1], seq_len[r1], min_q);
        out_score[p] = sc;
        u64 w[4];
        pack_name32(names, name_off[r0], name_len[r0], w);
        out_w0[p] = w[0];
        out_w1[p] = w[1];
        out_w2[p] = w[2];
        out_w3[p] = w[3];
    }
}

__device__ __forceinline__ int dec_len(long long v) {
    int n = 1;
    if (v < 0) { ++n; v = -v; }
    while (v >= 10) { v /= 10; ++n; }
    return n;
}

__device__ __forceinline__ long long put_dec(u8* dst, long long pos, long long v) {
    if (v < 0) { dst[pos++] = '-'; v = -v; }
    char tmp[20];
    int k = 0;
    do { tmp[k++] = (char)('0' + (v % 10)); v /= 10; } while (v);
    while (k) dst[pos++] = (u8)tmp[--k];
    return pos;
}

// Format fragments as Cell Ranger BED/TSV lines: "<chrom>\t<start>\t<end>\t<barcode><suffix>\t<count>\n"
// When out == 0, writes each line's byte length into sizes[i]; otherwise writes bytes at out + out_off[i].
extern "C" __global__ void format_fragments_tsv(
    long long n,
    const int* ref, const int* start, const int* end, const u64* bc, const int* count,
    const u8* ctg_names, const long long* ctg_off,
    int cb_len, const u8* sfx, int sfx_len,
    long long* sizes, u8* out, const long long* out_off) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int r = ref[i];
    long long c0 = ctg_off[r], c1 = ctg_off[r + 1];
    long long clen = c1 - c0;
    if (!out) {
        sizes[i] = clen + 1 + dec_len(start[i]) + 1 + dec_len(end[i]) + 1
                 + cb_len + sfx_len + 1 + dec_len(count[i]) + 1;
        return;
    }
    long long p = out_off[i];
    for (long long k = c0; k < c1; ++k) out[p++] = ctg_names[k];
    out[p++] = '\t';
    p = put_dec(out, p, start[i]);
    out[p++] = '\t';
    p = put_dec(out, p, end[i]);
    out[p++] = '\t';
    static const char ACGT[4] = {'A', 'C', 'G', 'T'};
    u64 v = bc[i];
    for (int k = cb_len - 1; k >= 0; --k) {
        out[p + k] = (u8)ACGT[v & 3u];
        v >>= 2;
    }
    p += cb_len;
    for (int k = 0; k < sfx_len; ++k) out[p++] = sfx[k];
    out[p++] = '\t';
    p = put_dec(out, p, count[i]);
    out[p++] = '\n';
}
"""

_module = None


def _kernel(name: str):
    global _module
    import cupy as cp

    if _module is None:
        _module = cp.RawModule(code=_SOURCE, options=("-std=c++14",))
    return _module.get_function(name)


def _keep_mask(names: list[str], keep_chroms: Sequence[str] | None, drop_chroms: Sequence[str]) -> np.ndarray:
    if keep_chroms is not None:
        keep_set = set(keep_chroms)
        mask = np.array([n in keep_set for n in names], dtype=np.uint8)
    else:
        mask = np.ones(len(names), dtype=np.uint8)
    if drop_chroms:
        drop_set = set(drop_chroms)
        for i, n in enumerate(names):
            if n in drop_set:
                mask[i] = 0
    return mask


def _collapse_gpu(
    ref,
    fwd5,
    rev5,
    cb,
    count,
    require_rep: bool,
    score=None,
    pass_f=None,
    w0=None,
    w1=None,
    w2=None,
    w3=None,
):
    """Collapse rows sharing ``(cb, ref, fwd5, rev5)`` on GPU.

    Preserves ``count = sum(count)`` and, when ``require_rep``, the representative with the highest
    ``score`` (ties broken by lexicographically smallest read name ``(w0, w1, w2, w3)``).
    """
    import cupy as cp

    n = int(ref.size)
    if n == 0:
        empty = (ref, fwd5, rev5, cb, count)
        return (*empty, score, pass_f, w0, w1, w2, w3) if require_rep else empty

    if require_rep:
        inv_score = (~score.astype(cp.uint32)).astype(cp.uint64)
        order = cp.lexsort(
            cp.stack(
                [
                    w3,
                    w2,
                    w1,
                    w0,
                    inv_score,
                    rev5.astype(cp.uint64),
                    fwd5.astype(cp.uint64),
                    ref.astype(cp.uint64),
                    cb.astype(cp.uint64),
                ]
            )
        )
    else:
        order = cp.lexsort(
            cp.stack([rev5.astype(cp.uint64), fwd5.astype(cp.uint64), ref.astype(cp.uint64), cb.astype(cp.uint64)])
        )

    ref, fwd5, rev5, cb, count = ref[order], fwd5[order], rev5[order], cb[order], count[order]
    new = cp.ones(n, dtype=cp.bool_)
    new[1:] = (cb[1:] != cb[:-1]) | (ref[1:] != ref[:-1]) | (fwd5[1:] != fwd5[:-1]) | (rev5[1:] != rev5[:-1])
    first = cp.flatnonzero(new)
    gid = cp.cumsum(new) - 1
    m = int(first.size)
    # exact int64 segment sum (avoids float64 precision loss in bincount weights for huge counts)
    cs = cp.cumsum(count.astype(cp.int64))
    ends = cp.empty(m, dtype=cp.int64)
    ends[:-1] = first[1:] - 1
    ends[-1] = n - 1
    seg_sum = cs[ends] - cp.where(first > 0, cs[cp.maximum(first - 1, 0)], 0)
    del gid, new, cs, ends

    out = (ref[first], fwd5[first], rev5[first], cb[first], seg_sum.astype(cp.int32))
    if not require_rep:
        return out
    return (
        *out,
        score[order][first],
        pass_f[order][first],
        w0[order][first],
        w1[order][first],
        w2[order][first],
        w3[order][first],
    )


@dataclass
class FragmentStats:
    """Summary counts from on-the-fly fragment calling."""

    pairs_seen: int = 0
    candidate_pairs: int = 0
    fragments: int = 0
    dropped_no_rep: int = 0
    barcodes: dict = field(default_factory=dict)


class FragmentCollector:
    """Accumulates candidate ATAC fragments across GPU alignment groups and writes sorted ``fragments.tsv[.gz]``."""

    def __init__(
        self,
        index: BwaIndex,
        matcher: BarcodeMatcher,
        *,
        min_mapq: int = 31,
        shift: tuple[int, int] = (4, -5),
        max_mate_distance: int | None = 5000,
        require_proper_pair: bool = False,
        require_representative: bool = True,
        min_length: int = 1,
        keep_chroms: Sequence[str] | None = None,
        drop_chroms: Sequence[str] = (),
    ):
        import cupy as cp

        self.index = index
        self.matcher = matcher
        self.min_mapq = min_mapq
        self.shift = shift
        self.max_mate_distance = -1 if max_mate_distance is None else int(max_mate_distance)
        self.require_proper_pair = require_proper_pair
        self.require_representative = require_representative
        self.min_length = min_length
        self.keep_ref = cp.asarray(_keep_mask([c.name for c in index.contigs], keep_chroms, drop_chroms))
        self.ref_len = cp.asarray([c.length for c in index.contigs], dtype=cp.int32)
        self.stats = FragmentStats()

        # Host chunks: exact-barcode rows (already collapsed per group), single-1MM rows, multi-1MM rows
        self._exact: list[tuple] = []
        self._one: list[tuple] = []
        self._multi: list[tuple] = []

    def add(self, batch, jb, al, bm: BatchBarcodes) -> None:
        """Extract candidate fragments from one aligned paired-end GPU group."""
        import cupy as cp

        n_pairs = len(batch) // 2
        if n_pairs == 0:
            return
        self.stats.pairs_seen += n_pairs
        req_rep = self.require_representative

        keep = cp.empty(n_pairs, dtype=cp.uint8)
        pass_f = cp.empty(n_pairs, dtype=cp.uint8)
        ref = cp.empty(n_pairs, dtype=cp.int32)
        fwd5 = cp.empty(n_pairs, dtype=cp.int32)
        rev5 = cp.empty(n_pairs, dtype=cp.int32)
        if req_rep:
            score = cp.empty(n_pairs, dtype=cp.int32)
            w0, w1, w2, w3 = (cp.empty(n_pairs, dtype=cp.uint64) for _ in range(4))
        else:
            score = w0 = w1 = w2 = w3 = cp.empty(1, dtype=cp.uint64)

        _kernel("extract_fragments")(
            ((n_pairs + THREADS - 1) // THREADS,),
            (THREADS,),
            (
                np.int32(n_pairs),
                jb.start,
                jb.jobs,
                al.rid,
                al.pos,
                al.rev,
                al.n_cigar,
                al.cig_start,
                al.cigars,
                batch.quals,
                batch.offsets,
                batch.lengths,
                batch.names,
                batch.name_offsets,
                batch.name_lengths,
                bm.match,
                self.keep_ref,
                self.ref_len,
                np.int32(self.min_mapq),
                np.int32(self.shift[0]),
                np.int32(self.shift[1]),
                np.int32(self.max_mate_distance),
                np.int32(1 if self.require_proper_pair else 0),
                np.int32(self.min_length),
                np.int32(1 if req_rep else 0),
                np.int32(MIN_MARKDUP_Q),
                keep,
                pass_f,
                ref,
                fwd5,
                rev5,
                score,
                w0,
                w1,
                w2,
                w3,
            ),
        )

        idx = cp.flatnonzero(keep)
        if not idx.size:
            return
        self.stats.candidate_pairs += int(idx.size)

        mt = bm.match[idx]
        cb = bm.cb[idx]
        ref, fwd5, rev5, pass_f = ref[idx], fwd5[idx], rev5[idx], pass_f[idx]
        if req_rep:
            score, w0, w1, w2, w3 = score[idx], w0[idx], w1[idx], w2[idx], w3[idx]

        def _pack_host(sel, cb_arr, cnt_arr):
            if req_rep:
                return (
                    ref[sel].get(),
                    fwd5[sel].get(),
                    rev5[sel].get(),
                    cb_arr.get(),
                    cnt_arr.get(),
                    score[sel].get(),
                    pass_f[sel].get(),
                    w0[sel].get(),
                    w1[sel].get(),
                    w2[sel].get(),
                    w3[sel].get(),
                )
            return (ref[sel].get(), fwd5[sel].get(), rev5[sel].get(), cb_arr.get(), cnt_arr.get())

        # 1. Exact matches (match == 0): collapse immediately on GPU within this group
        ex = cp.flatnonzero(mt == 0)
        if ex.size:
            ex_cb = self.matcher.d_wl[cb[ex]] if self.matcher.wl_yes else cb[ex].astype(cp.uint64)
            ex_cnt = pass_f[ex].astype(cp.int32) if req_rep else cp.ones(ex.size, dtype=cp.int32)
            col = _collapse_gpu(
                ref[ex],
                fwd5[ex],
                rev5[ex],
                ex_cb,
                ex_cnt,
                req_rep,
                score[ex] if req_rep else None,
                pass_f[ex] if req_rep else None,
                w0[ex] if req_rep else None,
                w1[ex] if req_rep else None,
                w2[ex] if req_rep else None,
                w3[ex] if req_rep else None,
            )
            self._exact.append(tuple(a.get() for a in col))

        # 2. Single 1MM matches (match == 1): defer acceptance until final exact counts are known
        one = cp.flatnonzero(mt == 1)
        if one.size:
            cnt1 = pass_f[one].astype(cp.int32) if req_rep else cp.ones(one.size, dtype=cp.int32)
            self._one.append(_pack_host(one, cb[one].astype(cp.int32), cnt1))

        # 3. Multiple 1MM matches (match > 1): map back into bm.mm_rows for posterior resolution at finalize
        multi = cp.flatnonzero(mt > 1)
        if multi.size:
            pair_ids = idx[multi].get()
            pos = np.searchsorted(bm.mm_rows, pair_ids)
            cntm = pass_f[multi].astype(cp.int32) if req_rep else cp.ones(multi.size, dtype=cp.int32)
            base_cols = _pack_host(multi, cp.zeros(multi.size, dtype=cp.int32), cntm)
            self._multi.append((base_cols, bm.mcb[pos], bm.mq[pos], bm.nm[pos]))

    def write(self, path: str | Path, level: int = 2) -> FragmentStats:
        """Resolve 1MM barcodes globally, deduplicate, sort by ``(ref, start, end, bc)``, and write TSV/BGZF."""
        import cupy as cp

        req_rep = self.require_representative
        exact_cnt = self.matcher.exact_counts() if self.matcher.wl_yes else None
        wl = self.matcher.wl

        parts = list(self._exact)
        self._exact.clear()

        if self._one and exact_cnt is not None:
            for chunk in self._one:
                wl_idx = chunk[3]
                ok = exact_cnt[wl_idx] > 0
                if ok.any():
                    packed = wl[wl_idx[ok]]
                    parts.append((chunk[0][ok], chunk[1][ok], chunk[2][ok], packed, *(c[ok] for c in chunk[4:])))
            self._one.clear()

        if self._multi and exact_cnt is not None:
            for base_cols, mcb, mq, nm in self._multi:
                best, accept = resolve_multi(mcb, mq, nm, exact_cnt)
                if accept.any():
                    packed = wl[best[accept]]
                    parts.append(
                        (
                            base_cols[0][accept],
                            base_cols[1][accept],
                            base_cols[2][accept],
                            packed,
                            *(c[accept] for c in base_cols[4:]),
                        )
                    )
            self._multi.clear()

        path = Path(path)
        gz = path.suffix == ".gz"
        if not parts:
            # Empty valid file (with BGZF EOF block when .gz)
            if gz:
                with BamWriter(path, level=level):
                    pass
            else:
                path.write_bytes(b"")
            self.stats.barcodes = self.matcher.summary()
            return self.stats

        ncol = len(parts[0])
        cols = [np.concatenate([p[k] for p in parts]) for k in range(ncol)]
        del parts

        # Partition by contig so the final GPU dedup + sort stays bounded in VRAM and outputs in contig order
        refs = cols[0]
        n_ctg = len(self.index.contigs)
        order_ref = np.argsort(refs, kind="stable")
        cols = [c[order_ref] for c in cols]
        del order_ref
        refs = cols[0]
        bounds = np.searchsorted(refs, np.arange(n_ctg + 1, dtype=refs.dtype), side="left")

        ctg_names_bytes = [c.name.encode() for c in self.index.contigs]
        ctg_off_h = np.zeros(n_ctg + 1, dtype=np.int64)
        np.cumsum([len(x) for x in ctg_names_bytes], out=ctg_off_h[1:])
        ctg_names_gpu = cp.asarray(np.frombuffer(b"".join(ctg_names_bytes), dtype=np.uint8))
        ctg_off_gpu = cp.asarray(ctg_off_h)
        sfx_bytes = self.matcher.suffix.encode()
        sfx_gpu = cp.asarray(np.frombuffer(sfx_bytes or b"\0", dtype=np.uint8))
        cb_len = self.matcher.cb_len or 0
        fmt = _kernel("format_fragments_tsv")

        def _emit_tsv(writer, r_g, s_g, e_g, b_g, c_g) -> None:
            m = int(r_g.size)
            for lo in range(0, m, SLICE_ROWS):
                hi = min(m, lo + SLICE_ROWS)
                k = hi - lo
                grid = ((k + THREADS - 1) // THREADS,)
                sizes = cp.empty(k, dtype=cp.int64)
                args = (
                    np.int64(k),
                    r_g[lo:hi],
                    s_g[lo:hi],
                    e_g[lo:hi],
                    b_g[lo:hi],
                    c_g[lo:hi],
                    ctg_names_gpu,
                    ctg_off_gpu,
                    np.int32(cb_len),
                    sfx_gpu,
                    np.int32(len(sfx_bytes)),
                    sizes,
                )
                fmt(grid, (THREADS,), (*args, np.uint64(0), np.uint64(0)))
                off = cp.zeros(k + 1, dtype=cp.int64)
                cp.cumsum(sizes, out=off[1:])
                buf = cp.empty(int(off[-1]), dtype=cp.uint8)
                fmt(grid, (THREADS,), (*args, buf, off))
                if gz:
                    writer.write(buf)
                else:
                    writer.write(buf.get().tobytes())
                del sizes, off, buf

        total_frags = 0
        dropped_no_rep = 0
        with BamWriter(path, level=level) if gz else open(path, "wb") as writer:
            # Batch small contigs together up to ~4M rows per GPU pass; large contigs run one at a time
            c0 = 0
            while c0 < n_ctg:
                lo = int(bounds[c0])
                c1 = c0 + 1
                while c1 < n_ctg and int(bounds[c1 + 1]) - lo <= SLICE_ROWS:
                    c1 += 1
                hi = int(bounds[c1])
                c0 = c1
                if hi <= lo:
                    continue
                g = [cp.asarray(c[lo:hi]) for c in cols]
                col = _collapse_gpu(
                    g[0],
                    g[1],
                    g[2],
                    g[3],
                    g[4],
                    req_rep,
                    g[5] if req_rep else None,
                    g[6] if req_rep else None,
                    g[7] if req_rep else None,
                    g[8] if req_rep else None,
                    g[9] if req_rep else None,
                    g[10] if req_rep else None,
                )
                del g
                r_g, f5_g, r5_g, b_g, cnt_g = col[:5]
                if req_rep:
                    rep_pass = col[6]
                    has_pass = cnt_g > 0
                    dropped_no_rep += int((has_pass & (rep_pass == 0)).sum())
                    keep = has_pass & (rep_pass != 0)
                    r_g, f5_g, r5_g, b_g, cnt_g = r_g[keep], f5_g[keep], r5_g[keep], b_g[keep], cnt_g[keep]
                else:
                    keep = cnt_g > 0
                    r_g, f5_g, r5_g, b_g, cnt_g = r_g[keep], f5_g[keep], r5_g[keep], b_g[keep], cnt_g[keep]
                del col
                if not r_g.size:
                    continue

                # Apply Tn5 shift and clip end to contig length
                s_g = f5_g + np.int32(self.shift[0])
                e_g = cp.minimum(r5_g + np.int32(self.shift[1]), self.ref_len[r_g])
                del f5_g, r5_g

                # Sort by Cell Ranger / tabix order: (ref, start, end, bc) and merge any rows clipped to same end
                bias = np.int64(1 << 31)
                order = cp.lexsort(
                    cp.stack(
                        [
                            b_g.astype(cp.uint64),
                            (e_g.astype(cp.int64) + bias).astype(cp.uint64),
                            (s_g.astype(cp.int64) + bias).astype(cp.uint64),
                            r_g.astype(cp.uint64),
                        ]
                    )
                )
                r_g, s_g, e_g, b_g, cnt_g = r_g[order], s_g[order], e_g[order], b_g[order], cnt_g[order]
                del order
                if r_g.size > 1:
                    same = (r_g[1:] == r_g[:-1]) & (s_g[1:] == s_g[:-1]) & (e_g[1:] == e_g[:-1]) & (b_g[1:] == b_g[:-1])
                    if bool(same.any()):
                        new = cp.ones(r_g.size, dtype=cp.bool_)
                        new[1:] = ~same
                        first = cp.flatnonzero(new)
                        cs = cp.cumsum(cnt_g.astype(cp.int64))
                        ends = cp.empty(first.size, dtype=cp.int64)
                        ends[:-1] = first[1:] - 1
                        ends[-1] = r_g.size - 1
                        cnt_g = (cs[ends] - cp.where(first > 0, cs[cp.maximum(first - 1, 0)], 0)).astype(cp.int32)
                        r_g, s_g, e_g, b_g = r_g[first], s_g[first], e_g[first], b_g[first]

                total_frags += int(r_g.size)
                _emit_tsv(writer, r_g, s_g, e_g, b_g, cnt_g)
                del r_g, s_g, e_g, b_g, cnt_g

        self.stats.fragments = total_frags
        self.stats.dropped_no_rep = dropped_no_rep
        self.stats.barcodes = self.matcher.summary()
        return self.stats
