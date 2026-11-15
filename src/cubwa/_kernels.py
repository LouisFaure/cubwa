"""CUDA kernels of cubwa, ported from bwa 0.7.19, compiled once per process and read length."""

from __future__ import annotations

from functools import cache

SOURCE = r"""
typedef unsigned long long u64;
typedef unsigned int u32;

struct Intv { u64 x[3]; u64 info; };  // bwtintv_t

struct Fm {
    const u32* bwt;
    u64 primary;
    u64 L2[5];
};

// --------------------------------------------------------------- FM index (bwt.c)

// Count of base c among the 16 2-bit symbols of w
__device__ __forceinline__ int count_base(u32 w, int c) {
    u32 y = ((c & 2) ? w : ~w) >> 1 & ((c & 1) ? w : ~w) & 0x55555555u;
    return __popc(y);
}

// One 128-symbol block of the BWT: the counts before it, then 8 words of 16 symbols
struct Block { uint4 q[4]; };

__device__ __forceinline__ void load_block(const Fm& fm, u64 k, Block& b) {
    const uint4* p = (const uint4*)(fm.bwt + ((k >> 7) << 4));
    for (int i = 0; i < 4; ++i) b.q[i] = __ldg(p + i);
}

__device__ __forceinline__ u32 word(const Block& b, int i) {  // word i of the 8 BWT words
    const uint4& v = b.q[2 + (i >> 2)];
    int j = i & 3;
    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}

// bwt_occ4 from a loaded block: occurrences of A, C, G, T in bwt[0, k], k already shifted for the primary
__device__ __forceinline__ void occ4_block(const Block& b, u64 k, u64 cnt[4]) {
    const u64* c0 = (const u64*)&b.q[0];
    int n[4] = {0, 0, 0, 0};
    int last = (int)((k >> 4) & 7);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i > last) break;
        u32 w = word(b, i);
        if (i == last) w &= ~((1u << ((~k & 15) << 1)) - 1);
        for (int c = 0; c < 4; ++c) n[c] += count_base(w, c);
    }
    n[0] -= (int)(~k & 15);  // the masked symbols count as A
    for (int c = 0; c < 4; ++c) cnt[c] = c0[c] + n[c];
}

// bwt_occ4 at k and at l, with both blocks requested before either is counted
__device__ void occ4_2(const Fm& fm, u64 k, u64 l, u64 ck[4], u64 cl[4]) {
    bool zk = k == (u64)-1, zl = l == (u64)-1;
    k -= (k >= fm.primary);
    l -= (l >= fm.primary);
    Block bk, bl;
    if (!zk) load_block(fm, k, bk);
    if (!zl) load_block(fm, l, bl);
    if (zk) ck[0] = ck[1] = ck[2] = ck[3] = 0; else occ4_block(bk, k, ck);
    if (zl) cl[0] = cl[1] = cl[2] = cl[3] = 0; else occ4_block(bl, l, cl);
}

// bwt_extend: extend the bi-interval ik by one base, backward (is_back) or forward
__device__ void extend(const Fm& fm, const Intv& ik, Intv ok[4], int is_back) {
    u64 tk[4], tl[4];
    int nb = !is_back;
    occ4_2(fm, ik.x[nb] - 1, ik.x[nb] - 1 + ik.x[2], tk, tl);
    for (int i = 0; i < 4; ++i) {
        ok[i].x[nb] = fm.L2[i] + 1 + tk[i];
        ok[i].x[2] = tl[i] - tk[i];
    }
    ok[3].x[is_back] = ik.x[is_back] + (ik.x[nb] <= fm.primary && ik.x[nb] + ik.x[2] - 1 >= fm.primary);
    ok[2].x[is_back] = ok[3].x[is_back] + ok[3].x[2];
    ok[1].x[is_back] = ok[2].x[is_back] + ok[2].x[2];
    ok[0].x[is_back] = ok[1].x[is_back] + ok[1].x[2];
}

__device__ __forceinline__ void set_intv(const Fm& fm, int c, Intv& ik) {
    ik.x[0] = fm.L2[c] + 1;
    ik.x[2] = fm.L2[c + 1] - fm.L2[c];
    ik.x[1] = fm.L2[3 - c] + 1;
    ik.info = 0;
}

__device__ __forceinline__ void reverse(Intv* a, int n) {
    for (int j = 0; j < n >> 1; ++j) { Intv t = a[n - 1 - j]; a[n - 1 - j] = a[j]; a[j] = t; }
}

// The output of one read: up to cap intervals; n counts them all, also past cap
struct Out { Intv* a; int n; int cap; };

__device__ __forceinline__ void push(Out& o, const Intv& v) {
    if (o.n < o.cap) o.a[o.n] = v;
    ++o.n;
}

// bwt_smem1 (bwt_smem1a with max_intv = 0). The SMEMs go to o, those shorter than
// min_len left out, sorted by start. prev and curr hold MAX_LEN + 1 intervals.
__device__ int smem1(const Fm& fm, int len, const unsigned char* q, int x, int min_intv, int min_len, Out& o,
                     Intv* prev, Intv* curr) {
    if (q[x] > 3) return x + 1;
    if (min_intv < 1) min_intv = 1;
    Intv ik, ok[4];
    set_intv(fm, q[x], ik);
    ik.info = x + 1;
    int i, nc = 0, np;
    for (i = x + 1; i < len; ++i) {  // forward search
        if (q[i] < 4) {
            int c = 3 - q[i];
            extend(fm, ik, ok, 0);
            if (ok[c].x[2] != ik.x[2]) {
                curr[nc++] = ik;
                if (ok[c].x[2] < (u64)min_intv) break;
            }
            ik = ok[c];
            ik.info = i + 1;
        } else {
            curr[nc++] = ik;
            break;
        }
    }
    if (i == len) curr[nc++] = ik;
    reverse(curr, nc);
    int ret = (int)curr[0].info;
    Intv* t = curr; curr = prev; prev = t; np = nc;

    int seg = o.n, any = 0;
    long long last_start = 0;  // start of the last SMEM of this call, kept or not
    for (i = x - 1; i >= -1; --i) {  // backward search
        int c = i < 0 ? -1 : q[i] < 4 ? q[i] : -1;
        nc = 0;
        for (int j = 0; j < np; ++j) {
            const Intv& p = prev[j];
            if (c >= 0) extend(fm, p, ok, 1);
            if (c < 0 || ok[c].x[2] < (u64)min_intv) {
                if (nc == 0 && (!any || i + 1 < last_start)) {  // skip contained matches
                    Intv m = p;
                    m.info |= (u64)(i + 1) << 32;
                    any = 1;
                    last_start = i + 1;
                    if ((int)((u32)m.info - (u32)(m.info >> 32)) >= min_len) push(o, m);
                }
            } else if (nc == 0 || ok[c].x[2] != curr[nc - 1].x[2]) {
                ok[c].info = p.info;
                curr[nc++] = ok[c];
            }
        }
        if (nc == 0) break;
        t = curr; curr = prev; prev = t; np = nc;
    }
    if (o.n <= o.cap) reverse(o.a + seg, o.n - seg);  // sorted by start
    return ret;
}

// bwt_seed_strategy1: the LAST-like seed starting at x
__device__ int seed_strategy1(const Fm& fm, int len, const unsigned char* q, int x, int min_len, int max_intv,
                              Intv& m) {
    m.x[0] = m.x[1] = m.x[2] = m.info = 0;
    if (q[x] > 3) return x + 1;
    Intv ik, ok[4];
    set_intv(fm, q[x], ik);
    for (int i = x + 1; i < len; ++i) {
        if (q[i] < 4) {
            int c = 3 - q[i];
            extend(fm, ik, ok, 0);
            if (ok[c].x[2] < (u64)max_intv && i - x >= min_len) {
                m = ok[c];
                m.info = (u64)x << 32 | (u64)(i + 1);
                return i + 1;
            }
            ik = ok[c];
        } else return i + 1;
    }
    return len;
}

// Write the intervals of row t (read reads[t], cnt[t] of them) as columns, from start[read] on
extern "C" __global__ void scatter_intv(const Intv* out, int cap, const int* cnt, const int* reads, int m,
                                        const long long* start, u64* x0, u64* x1, u64* x2, int* qbeg, int* qend,
                                        int* read) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m || cnt[t] > cap) return;
    int r = reads[t];
    const Intv* a = out + (long long)t * cap;
    long long d = start[r];
    for (int j = 0; j < cnt[t]; ++j, ++d) {
        x0[d] = a[j].x[0]; x1[d] = a[j].x[1]; x2[d] = a[j].x[2];
        qbeg[d] = (int)(a[j].info >> 32); qend[d] = (int)(unsigned)a[j].info;
        read[d] = r;
    }
}

__device__ void sort_by_info(Out& o) {
    // equal keys (start << 32 | end) are equal intervals, so any order matches bwa's introsort
    for (int i = 1; i < o.n; ++i) {
        Intv v = o.a[i];
        int j = i - 1;
        while (j >= 0 && o.a[j].info > v.info) { o.a[j + 1] = o.a[j]; --j; }
        o.a[j + 1] = v;
    }
}

// mem_collect_intv (bwamem.c), one thread per read. Intervals of read reads[t] go to
// out[t * cap : ...], sorted by info; count[t] may exceed cap, then the read is redone.
//
// Tried and slower (git history): a state machine extending for the whole warp from one call
// site, with or without a shared read queue (0.96 s against 0.52 s on 500k reads of 150 bp).
extern "C" __global__ void collect_intv(const u32* bwt, u64 primary, const u64* L2,
                                        const unsigned char* seqs, const long long* off, const int* lens,
                                        const int* reads, int n_reads, Intv* out, int cap, int* count,
                                        int min_seed_len, int split_len, int split_width, int max_mem_intv) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_reads) return;
    int r = reads[t];
    Fm fm;
    fm.bwt = bwt; fm.primary = primary;
    for (int i = 0; i < 5; ++i) fm.L2[i] = L2[i];
    const unsigned char* q = seqs + off[r];
    int len = lens[r];
    Intv prev[MAX_LEN + 1], curr[MAX_LEN + 1];
    Out o; o.a = out + (long long)t * cap; o.n = 0; o.cap = cap;

    // first pass: all SMEMs
    int x = 0;
    while (x < len) {
        if (q[x] < 4) x = smem1(fm, len, q, x, 1, min_seed_len, o, prev, curr);
        else ++x;
    }
    // second pass: MEMs inside a long SMEM
    int old_n = o.n < o.cap ? o.n : o.cap;
    for (int k = 0; k < old_n; ++k) {
        Intv p = o.a[k];
        int start = (int)(p.info >> 32), end = (int)(u32)p.info;
        if (end - start < split_len || p.x[2] > (u64)split_width) continue;
        smem1(fm, len, q, (start + end) >> 1, (int)p.x[2] + 1, min_seed_len, o, prev, curr);
    }
    // third pass: LAST-like
    if (max_mem_intv > 0) {
        x = 0;
        while (x < len) {
            if (q[x] < 4) {
                Intv m;
                x = seed_strategy1(fm, len, q, x, min_seed_len, max_mem_intv, m);
                if (m.x[2] > 0) push(o, m);
            } else ++x;
        }
    }
    count[t] = o.n;
    if (o.n <= o.cap) sort_by_info(o);
}

"""


@cache
def module(max_len: int):
    """The kernels compiled for reads up to ``max_len`` bases."""
    import cupy as cp

    return cp.RawModule(code=SOURCE, options=("-std=c++14", f"-DMAX_LEN={max_len}"))


def kernel(name: str, max_len: int):
    return module(max_len).get_function(name)


def len_bucket(n: int) -> int:
    """Round a read length up, so few lengths need their own build."""
    return max(64, -(-n // 64) * 64)
