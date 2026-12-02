"""CUDA kernels of cubwa, ported from bwa 0.7.19, compiled once per process and read length."""

from __future__ import annotations

import os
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

// profiling counters, built with CUBWA_STATS set (see _kernels.module)
#ifdef CUBWA_STATS
__device__ unsigned long long cubwa_stats[16];
#define STAT_ADD(i, v) \
    do { if ((threadIdx.x & 31) == 0) atomicAdd(&cubwa_stats[i], (unsigned long long)(v)); } while (0)
#else
#define STAT_ADD(i, v) do { } while (0)
#endif

// --------------------------------------------------------------- FM index (bwt.c)

// Count of base c among the 16 2-bit symbols of w
__device__ __forceinline__ int count_base(u32 w, int c) {
    u32 y = ((c & 2) ? w : ~w) >> 1 & ((c & 1) ? w : ~w) & 0x55555555u;
    return __popc(y);
}

// One 128-symbol block of the BWT: the counts of A, C, G, T before it, then 8 words of 16 symbols. bwa writes
// the counts as 64-bit words (16 words a block); cubwa.index keeps their low halves (12 words, 48 bytes) when every
// count fits in 32 bits, and the kernels are built with CUBWA_WIDE_INDEX otherwise.
#ifdef CUBWA_WIDE_INDEX
#define BLOCK_Q 4
#define BLOCK_C 2
__device__ __forceinline__ u64 block_count(const uint4* q, int c) {
    const uint4& h = q[c >> 1];
    return (c & 1) ? ((u64)h.w << 32 | h.z) : ((u64)h.y << 32 | h.x);
}
#else
#define BLOCK_Q 3
#define BLOCK_C 1
__device__ __forceinline__ u64 block_count(const uint4* q, int c) {
    return c == 0 ? q[0].x : c == 1 ? q[0].y : c == 2 ? q[0].z : q[0].w;
}
#endif
struct Block { uint4 q[BLOCK_Q]; };

__device__ __forceinline__ const uint4* block_at(const u32* bwt, u64 k) {
    return (const uint4*)(bwt + (k >> 7) * (4 * BLOCK_Q));
}

__device__ __forceinline__ void load_block(const Fm& fm, u64 k, Block& b) {
    const uint4* p = block_at(fm.bwt, k);
    for (int i = 0; i < BLOCK_Q; ++i) b.q[i] = __ldg(p + i);
}

__device__ __forceinline__ u32 word(const Block& b, int i) {  // word i of the 8 BWT words
    const uint4& v = b.q[BLOCK_C + (i >> 2)];
    int j = i & 3;
    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}

// bwt_occ4 from a loaded block: occurrences of A, C, G, T in bwt[0, k], k already shifted for the primary.
// Per word, the high and the low bits of the 16 symbols: T has both, G the high one, C the low one.
__device__ __forceinline__ void occ4_block(const Block& b, u64 k, u64 cnt[4]) {
    int nt = 0, nhi = 0, nlo = 0;
    int last = (int)((k >> 4) & 7);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i > last) break;
        u32 w = word(b, i);
        if (i == last) w &= ~((1u << ((~k & 15) << 1)) - 1);
        u32 hi = w >> 1 & 0x55555555u, lo = w & 0x55555555u;
        nt += __popc(hi & lo); nhi += __popc(hi); nlo += __popc(lo);
    }
    int n1 = nlo - nt, n2 = nhi - nt;
    int n0 = 16 * (last + 1) - n1 - n2 - nt - (int)(~k & 15);  // the masked symbols count as A
    cnt[0] = block_count(b.q, 0) + n0; cnt[1] = block_count(b.q, 1) + n1;
    cnt[2] = block_count(b.q, 2) + n2; cnt[3] = block_count(b.q, 3) + nt;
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

// An interval of the lists of smem1 in 16 bytes: the low 32 bits of x[0..2], then their bits 32-35 and the end
// of the match (the lists hold no start). Needs a BWT shorter than 2^36 (cubwa.seeds checks).
struct IntvP { u32 a, b, c, d; };

__device__ __forceinline__ IntvP pack(const Intv& v) {
    IntvP p;
    p.a = (u32)v.x[0]; p.b = (u32)v.x[1]; p.c = (u32)v.x[2];
    p.d = (u32)(v.x[0] >> 32) | (u32)(v.x[1] >> 32) << 4 | (u32)(v.x[2] >> 32) << 8 | (u32)v.info << 12;
    return p;
}

__device__ __forceinline__ Intv unpack(const IntvP& p) {
    Intv v;
    v.x[0] = (u64)(p.d & 15) << 32 | p.a;
    v.x[1] = (u64)(p.d >> 4 & 15) << 32 | p.b;
    v.x[2] = (u64)(p.d >> 8 & 15) << 32 | p.c;
    v.info = p.d >> 12;
    return v;
}

// bwt_smem1 (bwt_smem1a with max_intv = 0). The SMEMs go to o, those shorter than
// min_len left out, sorted by start. prev and curr hold MAX_LEN + 1 intervals.
__device__ int smem1(const Fm& fm, int len, const unsigned char* q, int x, int min_intv, int min_len, Out& o,
                     IntvP* prev, IntvP* curr) {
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
                curr[nc++] = pack(ik);
                if (ok[c].x[2] < (u64)min_intv) break;
            }
            ik = ok[c];
            ik.info = i + 1;
        } else {
            curr[nc++] = pack(ik);
            break;
        }
    }
    if (i == len) curr[nc++] = pack(ik);
    for (int j = 0; j < nc >> 1; ++j) { IntvP t = curr[nc - 1 - j]; curr[nc - 1 - j] = curr[j]; curr[j] = t; }
    int ret = (int)(curr[0].d >> 12);
    IntvP* t = curr; curr = prev; prev = t; np = nc;

    int seg = o.n, any = 0;
    long long last_start = 0;  // start of the last SMEM of this call, kept or not
    for (i = x - 1; i >= -1; --i) {  // backward search
        int c = i < 0 ? -1 : q[i] < 4 ? q[i] : -1;
        nc = 0;
        u64 last_x2 = 0;  // the size of curr[nc - 1]
        for (int j = 0; j < np; ++j) {
            Intv p = unpack(prev[j]);
            if (c >= 0) extend(fm, p, ok, 1);
            if (c < 0 || ok[c].x[2] < (u64)min_intv) {
                if (nc == 0 && (!any || i + 1 < last_start)) {  // skip contained matches
                    Intv m = p;
                    m.info |= (u64)(i + 1) << 32;
                    any = 1;
                    last_start = i + 1;
                    if ((int)((u32)m.info - (u32)(m.info >> 32)) >= min_len) push(o, m);
                    if (o.n > o.cap) return ret;  // out of room: the read is redone by collect_intv_warp
                }
            } else if (nc == 0 || ok[c].x[2] != last_x2) {
                ok[c].info = p.info;
                curr[nc++] = pack(ok[c]);
                last_x2 = ok[c].x[2];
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
// With n_first set, the second pass is left out (reseed_warp runs it), n_first[t] counts the SMEMs of the first
// pass, at the start of the output, and the output is left unsorted.
extern "C" __global__ void collect_intv(const u32* bwt, u64 primary, const u64* L2,
                                        const unsigned char* seqs, const long long* off, const int* lens,
                                        const int* reads, int n_reads, Intv* out, int cap, int* count,
                                        int min_seed_len, int split_len, int split_width, int max_mem_intv,
                                        int* n_first) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_reads) return;
    int r = reads[t];
    Fm fm;
    fm.bwt = bwt; fm.primary = primary;
    for (int i = 0; i < 5; ++i) fm.L2[i] = L2[i];
    const unsigned char* q = seqs + off[r];
    int len = lens[r];
    IntvP prev[MAX_LEN + 1], curr[MAX_LEN + 1];
    Out o; o.a = out + (long long)t * cap; o.n = 0; o.cap = cap;

    // first pass: all SMEMs
    int x = 0;
    while (x < len && o.n <= o.cap) {
        if (q[x] < 4) x = smem1(fm, len, q, x, 1, min_seed_len, o, prev, curr);
        else ++x;
    }
    // second pass: MEMs inside a long SMEM
    int old_n = o.n < o.cap ? o.n : o.cap;
    if (n_first) {
        n_first[t] = o.n;
        old_n = 0;
    }
    for (int k = 0; k < old_n && o.n <= o.cap; ++k) {
        Intv p = o.a[k];
        int start = (int)(p.info >> 32), end = (int)(u32)p.info;
        if (end - start < split_len || p.x[2] > (u64)split_width) continue;
        smem1(fm, len, q, (start + end) >> 1, (int)p.x[2] + 1, min_seed_len, o, prev, curr);
    }
    // third pass: LAST-like
    if (max_mem_intv > 0) {
        x = 0;
        while (x < len && o.n <= o.cap) {
            if (q[x] < 4) {
                Intv m;
                x = seed_strategy1(fm, len, q, x, min_seed_len, max_mem_intv, m);
                if (m.x[2] > 0) push(o, m);
            } else ++x;
        }
    }
    count[t] = o.n;  // over cap: the read stopped early, collect_intv_warp redoes it
    if (o.n <= o.cap && !n_first) sort_by_info(o);  // with n_first, merge_intv sorts
}

// bwt_smem1 for one warp (lane-uniform result). The forward search runs in every lane; in the backward
// search the lanes extend the intervals of prev 32 at a time, and the order-dependent steps of bwa (which
// extensions are kept in curr, which match is output) come from warp votes. prev, curr: MAX_LEN + 1
// intervals each, in this warp's shared memory; lane 0 writes o.
// lcap: the room of prev and curr; past it the call stops with o.n = o.cap + 1, so the caller redoes the read.
__device__ int smem1_warp(const Fm& fm, int len, const unsigned char* q, int x, int min_intv, int min_len, Out& o,
                          Intv* prev, Intv* curr, int lcap = MAX_LEN + 1) {
    const unsigned FULL = 0xffffffffu;
    int lane = threadIdx.x & 31;
    unsigned below = (1u << lane) - 1;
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
                if (nc == lcap) break;
                if (lane == 0) curr[nc] = ik;
                ++nc;
                if (ok[c].x[2] < (u64)min_intv) break;
            }
            ik = ok[c];
            ik.info = i + 1;
        } else {
            if (nc < lcap && lane == 0) curr[nc] = ik;
            ++nc;
            break;
        }
    }
    if (i == len) {
        if (nc < lcap && lane == 0) curr[nc] = ik;
        ++nc;
    }
    if (nc >= lcap) {  // out of room (one more might be needed)
        o.n = o.cap + 1;
        __syncwarp();
        return len;
    }
    __syncwarp();
    for (int j = lane; j < nc >> 1; j += 32) { Intv t = curr[nc - 1 - j]; curr[nc - 1 - j] = curr[j]; curr[j] = t; }
    __syncwarp();
    int ret = (int)curr[0].info;
    Intv* t = curr; curr = prev; prev = t; np = nc;

    int seg = o.n, any = 0;
    long long last_start = 0;
    for (i = x - 1; i >= -1; --i) {  // backward search
        int c = i < 0 ? -1 : q[i] < 4 ? q[i] : -1;
        nc = 0;
        int emit = -1;           // the first failing interval, when no extension was kept before it
        bool have = false;       // an extension above min_intv before this chunk
        u64 have_x2 = 0;         // its size: an extension is kept when its size differs from the one before
        for (int j0 = 0; j0 < np; j0 += 32) {
            int j = j0 + lane;
            bool in = j < np, fail = in;
            Intv okc;
            okc.x[0] = okc.x[1] = okc.x[2] = okc.info = 0;
            if (in && c >= 0) {
                extend(fm, prev[j], ok, 1);
                okc = ok[c];
                fail = okc.x[2] < (u64)min_intv;
            }
            bool pass = in && !fail;
            unsigned pm = __ballot_sync(FULL, pass), fmask = __ballot_sync(FULL, fail);
            int pl = 31 - __clz(pm & below);  // the passing lane before this one, -1 if none
            u64 px2 = __shfl_sync(FULL, okc.x[2], pl < 0 ? 0 : pl);
            bool keep = pass && (pl >= 0 ? okc.x[2] != px2 : (!have || okc.x[2] != have_x2));
            unsigned km = __ballot_sync(FULL, keep);
            if (emit < 0 && nc == 0 && fmask) {
                int f0 = __ffs(fmask) - 1;
                if ((km & ((1u << f0) - 1)) == 0) emit = j0 + f0;
            }
            if (keep) {
                okc.info = prev[j].info;
                curr[nc + __popc(km & below)] = okc;
            }
            nc += __popc(km);
            if (pm) { have = true; have_x2 = __shfl_sync(FULL, okc.x[2], 31 - __clz(pm)); }
        }
        if (emit >= 0 && (!any || i + 1 < last_start)) {  // skip contained matches
            Intv m = prev[emit];
            m.info |= (u64)(i + 1) << 32;
            any = 1;
            last_start = i + 1;
            if ((int)((u32)m.info - (u32)(m.info >> 32)) >= min_len) {
                if (lane == 0 && o.n < o.cap) o.a[o.n] = m;
                ++o.n;
            }
        }
        __syncwarp();
        if (nc == 0) break;
        t = curr; curr = prev; prev = t; np = nc;
    }
    if (o.n <= o.cap) {  // sorted by start
        int n = o.n - seg;
        for (int j = lane; j < n >> 1; j += 32) {
            Intv v = o.a[seg + n - 1 - j]; o.a[seg + n - 1 - j] = o.a[seg + j]; o.a[seg + j] = v;
        }
    }
    __syncwarp();
    return ret;
}

// mem_collect_intv for the reads collect_intv ran out of room for, one warp per read (the backward searches
// of repetitive reads hold many intervals). Intervals of read reads[w] go to out[w * cap : ...].
extern "C" __global__ void collect_intv_warp(const u32* bwt, u64 primary, const u64* L2,
                                             const unsigned char* seqs, const long long* off, const int* lens,
                                             const int* reads, int n_reads, Intv* out, int cap, int* count,
                                             int min_seed_len, int split_len, int split_width, int max_mem_intv) {
    extern __shared__ __align__(16) unsigned char smem_iv[];
    long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (w >= n_reads) return;  // whole warps
    Intv* prev = (Intv*)smem_iv + (threadIdx.x >> 5) * 2 * (MAX_LEN + 1);
    Intv* curr = prev + MAX_LEN + 1;
    int r = reads[w];
    Fm fm;
    fm.bwt = bwt; fm.primary = primary;
    for (int i = 0; i < 5; ++i) fm.L2[i] = L2[i];
    const unsigned char* q = seqs + off[r];
    int len = lens[r];
    Out o; o.a = out + w * cap; o.n = 0; o.cap = cap;
    int x = 0;
    while (x < len) {
        if (q[x] < 4) x = smem1_warp(fm, len, q, x, 1, min_seed_len, o, prev, curr);
        else ++x;
    }
    int old_n = o.n < o.cap ? o.n : o.cap;
    for (int k = 0; k < old_n; ++k) {
        Intv p = o.a[k];
        int start = (int)(p.info >> 32), end = (int)(u32)p.info;
        if (end - start < split_len || p.x[2] > (u64)split_width) continue;
        smem1_warp(fm, len, q, (start + end) >> 1, (int)p.x[2] + 1, min_seed_len, o, prev, curr);
    }
    if (max_mem_intv > 0) {
        x = 0;
        while (x < len) {
            if (q[x] < 4) {
                Intv m;
                x = seed_strategy1(fm, len, q, x, min_seed_len, max_mem_intv, m);
                if (m.x[2] > 0) {
                    if (lane == 0 && o.n < o.cap) o.a[o.n] = m;
                    ++o.n;
                }
            } else ++x;
        }
    }
    __syncwarp();
    if (lane == 0) {
        count[w] = o.n;
        if (o.n <= o.cap) sort_by_info(o);
    }
}


// The second seeding pass as jobs: one per SMEM of the first pass (out[t * cap + k], k < n_first[t]) long enough
// and with few enough hits, for the reads whose first and third passes fit in cap. Without job_read, counts the
// jobs of each read in njob; with it, lists them from jstart[t] on.
extern "C" __global__ void reseed_jobs(int n_reads, const Intv* out, int cap, const int* count, const int* n_first,
                                       int split_len, int split_width, int* njob, const long long* jstart,
                                       int* job_read, int* job_k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_reads) return;
    int n = 0;
    if (count[t] <= cap) {
        long long d = job_read ? jstart[t] : 0;
        for (int k = 0; k < n_first[t]; ++k) {
            const Intv& p = out[(long long)t * cap + k];
            int start = (int)(p.info >> 32), end = (int)(u32)p.info;
            if (end - start < split_len || p.x[2] > (u64)split_width) continue;
            if (job_read) { job_read[d + n] = t; job_k[d + n] = k; }
            ++n;
        }
    }
    if (!job_read) njob[t] = n;
}

// The second seeding pass, one warp per job (see reseed_jobs): bwt_smem1 from the middle of the SMEM, the
// matches to jout[j * jcap : ...], their count to jcount[j] (also past jcap, or jcap + 1 when the lists of
// bwt_smem1 need more than lcap intervals).
extern "C" __global__ void reseed_warp(const u32* bwt, u64 primary, const u64* L2, const unsigned char* seqs,
                                       const long long* off, const int* lens, const int* reads, int n_jobs,
                                       const int* job_read, const int* job_k, const Intv* out, int cap,
                                       Intv* jout, int jcap, int* jcount, int min_seed_len, int lcap) {
    extern __shared__ __align__(16) unsigned char smem_rs[];
    long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (w >= n_jobs) return;  // whole warps
    Intv* prev = (Intv*)smem_rs + (threadIdx.x >> 5) * 2 * lcap;
    Intv* curr = prev + lcap;
    int t = job_read[w], r = reads[t];
    Fm fm;
    fm.bwt = bwt; fm.primary = primary;
    for (int i = 0; i < 5; ++i) fm.L2[i] = L2[i];
    const unsigned char* q = seqs + off[r];
    Intv p = out[(long long)t * cap + job_k[w]];
    int start = (int)(p.info >> 32), end = (int)(u32)p.info;
    Out o; o.a = jout + w * jcap; o.n = 0; o.cap = jcap;
    smem1_warp(fm, lens[r], q, (start + end) >> 1, (int)p.x[2] + 1, min_seed_len, o, prev, curr, lcap);
    if (lane == 0) jcount[w] = o.n;
}

// The intervals of read t of the three passes, sorted by info, as columns from start[t] on: cnt[t] in
// out[t * cap : ...], then those of its jobs jstart[t] : jstart[t + 1]. For the reads listed in rows, which the
// caller checked fit: cnt[t] <= cap, no job past jcap, MERGE_CAP in all at most.
#define MERGE_CAP 64
extern "C" __global__ void merge_intv(int m, const int* rows, const Intv* out, int cap, const int* cnt,
                                      const long long* jstart, const Intv* jout, int jcap, const int* jcount,
                                      const long long* start, u64* x0, u64* x1, u64* x2, int* qbeg, int* qend,
                                      int* read) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    int t = rows[i];
    Intv buf[MERGE_CAP];
    Out o; o.a = buf; o.n = 0; o.cap = MERGE_CAP;
    const Intv* a = out + (long long)t * cap;
    for (int j = 0; j < cnt[t]; ++j) push(o, a[j]);
    for (long long j = jstart[t]; j < jstart[t + 1]; ++j)
        for (int k = 0; k < jcount[j]; ++k) push(o, jout[j * jcap + k]);
    sort_by_info(o);
    long long d = start[t];
    for (int j = 0; j < o.n; ++j, ++d) {
        x0[d] = buf[j].x[0]; x1[d] = buf[j].x[1]; x2[d] = buf[j].x[2];
        qbeg[d] = (int)(buf[j].info >> 32); qend[d] = (int)(unsigned)buf[j].info;
        read[d] = t;
    }
}

// ------------------------------------------------------------------ SA lookup and chaining

__device__ __forceinline__ u32 uint4_at(const uint4& v, int j) {
    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}

// Sampled SA value i. bwa keeps 64-bit values with sa[0] = -1; cubwa.index keeps their low 32 bits in sa and
// bit 32 in sa_hi (one bit per value), when the BWT is shorter than 2^33.
__device__ __forceinline__ u64 sa_value(const void* sa, const u32* sa_hi, u64 i) {
#ifdef CUBWA_WIDE_INDEX
    return __ldg((const u64*)sa + i);
#else
    if (i == 0) return (u64)-1;
    return (u64)__ldg((const u32*)sa + i) | (u64)(__ldg(sa_hi + (i >> 5)) >> (i & 31) & 1) << 32;
#endif
}

// bwt_sa: the reference position of SA row k, walking to the nearest sampled row (sa_shift: log2 of the
// interval), with the block of each step in registers: the symbol, its count before the block and its count in
// the block all come from one load of the block
__device__ u64 bwt_sa_reg(const u32* bwt, u64 primary, const u64* L2, u64 seq_len, const void* sa,
                          const u32* sa_hi, int sa_shift, u64 k) {
    u64 s = 0, mask = ((u64)1 << sa_shift) - 1;
    while (k & mask) {
        ++s;
        if (k == primary) {
            k = 0;
            continue;
        }
        u64 x = k - (k > primary);
        const uint4* p = block_at(bwt, x);
        uint4 q[BLOCK_Q];
#pragma unroll
        for (int i = 0; i < BLOCK_Q; ++i) q[i] = __ldg(p + i);
        const uint4 &q2 = q[BLOCK_C], &q3 = q[BLOCK_C + 1];
        int last = (int)((x >> 4) & 7), sh = (int)((~x & 15) << 1);
        int c = (int)((uint4_at(last < 4 ? q2 : q3, last & 3) >> sh) & 3);
        u64 occ;
        if (k == seq_len) {
            occ = L2[c + 1] - L2[c];
        } else {
            int n = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i > last) break;
                u32 w = uint4_at(i < 4 ? q2 : q3, i & 3);
                if (i == last) w &= ~((1u << sh) - 1);
                n += count_base(w, c);
            }
            if (c == 0) n -= (int)(~x & 15);
            occ = block_count(q, c) + n;
        }
        k = L2[c] + occ;
    }
    return s + sa_value(sa, sa_hi, k >> sa_shift);
}

// bns_pos2rid: the contig holding forward position pos_f
__device__ int pos2rid(const long long* offsets, int n_seqs, long long l_pac, long long pos_f) {
    if (pos_f >= l_pac) return -1;
    int left = 0, mid = 0, right = n_seqs;
    while (left < right) {
        mid = (left + right) >> 1;
        if (pos_f >= offsets[mid]) {
            if (mid == n_seqs - 1) break;
            if (pos_f < offsets[mid + 1]) break;
            left = mid + 1;
        } else right = mid;
    }
    return mid;
}

__device__ __forceinline__ long long depos(long long l_pac, long long pos) {
    return pos >= l_pac ? (l_pac << 1) - 1 - pos : pos;
}

// bns_intv2rid: the contig of [rb, re), -1 when it spans two contigs, -2 across the strands
__device__ int intv2rid(const long long* offsets, int n_seqs, long long l_pac, long long rb, long long re) {
    if (rb < l_pac && re > l_pac) return -2;
    int rid_b = pos2rid(offsets, n_seqs, l_pac, depos(l_pac, rb));
    int rid_e = rb < re ? pos2rid(offsets, n_seqs, l_pac, depos(l_pac, re - 1)) : rid_b;
    return rid_b == rid_e ? rid_b : -1;
}

// The regions of read r (count[r] of them, words of 8 bytes each) from src at old_start[r] to dst at start[r],
// one warp per read
extern "C" __global__ void copy_regions(long long n, const long long* old_start, const int* count,
                                        const u64* src, const long long* start, u64* dst, int words) {
    long long r = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (r >= n) return;
    long long m = (long long)count[r] * words;
    const u64* s = src + old_start[r] * words;
    u64* d = dst + start[r] * words;
    for (long long k = lane; k < m; k += 32) d[k] = s[k];
}

// The position and contig of each hit: SA row sa_row[h], seed length len[h]
extern "C" __global__ void locate_hits(const u32* bwt, u64 primary, const u64* L2, u64 seq_len, const void* sa,
                                       const u32* sa_hi, u64 sa_intv, const long long* offsets, int n_seqs,
                                       long long l_pac, const u64* sa_row, const int* len, long long n,
                                       long long* rbeg, int* rid) {
    long long h = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= n) return;
    int sa_shift = __ffsll((long long)sa_intv) - 1;
    long long p = (long long)bwt_sa_reg(bwt, primary, L2, seq_len, sa, sa_hi, sa_shift, sa_row[h]);
    rbeg[h] = p;
    rid[h] = intv2rid(offsets, n_seqs, l_pac, p, p + len[h]);
}

// --- mem_chain: the kbtree of bwa (kbtree.h), keys compared by chain position. bwa sizes the
// nodes from KB_DEFAULT_SIZE = 512 bytes and a 40-byte mem_chain_t: t = 5.
#define KB_T 5
#define KB_MAX (2 * KB_T - 1)

// kpos[i]: the position of chain key[i] (fixed once the chain is made), kept next to the key for the searches
struct KbNode { long long kpos[KB_MAX]; int n, internal; int key[KB_MAX]; int ptr[KB_MAX + 1]; };

struct Chains {     // the chains of one read
    long long* pos; int* rid; int* n;
    long long* first_rbeg; int* first_qbeg;
    long long* last_rbeg; int* last_qbeg; int* last_len;
};

__device__ __forceinline__ int kb_cmp(long long a, long long b) { return (b < a) - (a < b); }

// The binary search of bwa finds the first key not below k; counting the keys below k gives the same index
__device__ int kb_getp_aux(const KbNode* x, long long k, int* r) {
    int tr, *rr = r ? r : &tr, n = x->n, begin = 0;
    if (n == 0) return -1;
#pragma unroll
    for (int j = 0; j < KB_MAX; ++j) begin += j < n && x->kpos[j] < k;
    if (begin == n) { *rr = 1; return n - 1; }
    if ((*rr = kb_cmp(k, x->kpos[begin])) < 0) --begin;
    return begin;
}

// kb_intervalp: the chain at or just before position k (-1 if none)
__device__ int kb_lower(const KbNode* nodes, int root, long long k) {
    int lower = -1, r = 0, x = root;
    while (x >= 0) {
        const KbNode* nd = nodes + x;
        int i = kb_getp_aux(nd, k, &r);
        if (i >= 0 && r == 0) return nd->key[i];
        if (i >= 0) lower = nd->key[i];
        if (!nd->internal) return lower;
        x = nd->ptr[i + 1];
    }
    return lower;
}

__device__ void kb_split(KbNode* nodes, int& n_nodes, int xi, int i, int yi) {
    KbNode* x = nodes + xi;
    KbNode* y = nodes + yi;
    int zi = n_nodes++;
    KbNode* z = nodes + zi;
    z->internal = y->internal;
    z->n = KB_T - 1;
    for (int j = 0; j < KB_T - 1; ++j) { z->key[j] = y->key[KB_T + j]; z->kpos[j] = y->kpos[KB_T + j]; }
    if (y->internal)
        for (int j = 0; j < KB_T; ++j) z->ptr[j] = y->ptr[KB_T + j];
    y->n = KB_T - 1;
    for (int j = x->n; j >= i + 1; --j) x->ptr[j + 1] = x->ptr[j];
    x->ptr[i + 1] = zi;
    for (int j = x->n - 1; j >= i; --j) { x->key[j + 1] = x->key[j]; x->kpos[j + 1] = x->kpos[j]; }
    x->key[i] = y->key[KB_T - 1];
    x->kpos[i] = y->kpos[KB_T - 1];
    ++x->n;
}

// kb_putp: insert chain c (at pos[c])
__device__ void kb_put(KbNode* nodes, int& n_nodes, int& root, const long long* pos, int c) {
    long long k = pos[c];
    if (nodes[root].n == KB_MAX) {
        int s = n_nodes++;
        nodes[s].internal = 1; nodes[s].n = 0; nodes[s].ptr[0] = root;
        kb_split(nodes, n_nodes, s, 0, root);
        root = s;
    }
    int xi = root;
    for (;;) {
        KbNode* x = nodes + xi;
        if (!x->internal) {
            int i = kb_getp_aux(x, k, 0);
            for (int j = x->n - 1; j > i; --j) { x->key[j + 1] = x->key[j]; x->kpos[j + 1] = x->kpos[j]; }
            x->key[i + 1] = c;
            x->kpos[i + 1] = k;
            ++x->n;
            return;
        }
        int i = kb_getp_aux(x, k, 0) + 1;
        if (nodes[x->ptr[i]].n == KB_MAX) {
            kb_split(nodes, n_nodes, xi, i, x->ptr[i]);
            if (kb_cmp(k, x->kpos[i]) > 0) ++i;
        }
        xi = x->ptr[i];
    }
}

// mem_chain (bwamem.c) for one read per thread. The hits of read r are hits[hstart[r] : hstart[r+1]],
// in bwa's order; hit h of interval iv. Chain scratch for read r starts at hstart[r], nodes at nstart[r].
// Output: for each hit, the chain it opened or joined (-1: skipped, -2: contained in a chain), and
// for each chain its rank in bwa's chain order; n_chains[r] and frac_rep[r].
extern "C" __global__ void chain_reads(int n_reads, const int* lens, const long long* istart, const int* qbeg,
                                       const int* qend, const u64* x2, const long long* hstart,
                                       const long long* hrbeg, const int* hrid, const int* hiv,
                                       const unsigned char* contig_alt, long long l_pac, int w, int max_chain_gap,
                                       int max_occ, int min_seed_len, long long* cpos, int* crid, int* cn,
                                       long long* cfr, int* cfq, long long* clr, int* clq, int* cll,
                                       const long long* nstart, KbNode* nodes_all, int* hit_chain, int* crank,
                                       int* n_chains, float* frac_rep) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_reads) return;
    long long h0 = hstart[r], h1 = hstart[r + 1];
    int len = lens[r];
    // frac_rep: the read covered by intervals with more than max_occ hits
    int b = 0, e = 0, l_rep = 0;
    for (long long i = istart[r]; i < istart[r + 1]; ++i) {
        if (x2[i] <= (u64)max_occ) continue;
        int sb = qbeg[i], se = qend[i];
        if (sb > e) { l_rep += e - b; b = sb; e = se; }
        else e = e > se ? e : se;
    }
    l_rep += e - b;
    frac_rep[r] = (float)l_rep / len;
    long long* pos = cpos + h0; int* rid = crid + h0; int* n = cn + h0;
    long long* fr = cfr + h0; int* fq = cfq + h0; long long* lr = clr + h0; int* lq = clq + h0; int* ll = cll + h0;
    KbNode* nodes = nodes_all + nstart[r];
    int nc = 0, n_nodes = 1, root = 0;
    nodes[0].n = 0; nodes[0].internal = 0;
    if (len < min_seed_len) h1 = h0;  // mem_chain returns no chain
    for (long long h = h0; h < h1; ++h) {
        int srid = hrid[h];
        if (srid < 0) { hit_chain[h] = -1; continue; }
        int iv = hiv[h];
        long long rb = hrbeg[h];
        int qb = qbeg[iv], sl = qend[iv] - qbeg[iv];
        int to_add = 1, joined = -1;
        if (nc > 0) {
            int c = kb_lower(nodes, root, rb);
            if (c >= 0 && srid == rid[c]) {  // test_and_merge
                long long rend = lr[c] + ll[c];
                int qe = lq[c] + ll[c];
                if (qb >= fq[c] && qb + sl <= qe && rb >= fr[c] && rb + sl <= rend) {
                    to_add = 0; joined = -2;  // contained seed; do nothing
                } else if (!((lr[c] < l_pac || fr[c] < l_pac) && rb >= l_pac)) {
                    long long x = qb - lq[c], y = rb - lr[c];
                    if (y >= 0 && x - y <= w && y - x <= w && x - ll[c] < max_chain_gap && y - ll[c] < max_chain_gap) {
                        lr[c] = rb; lq[c] = qb; ll[c] = sl; ++n[c];
                        to_add = 0; joined = c;
                    }
                }
            }
        }
        if (to_add) {
            int c = nc++;
            pos[c] = rb; rid[c] = srid; n[c] = 1;
            fr[c] = rb; fq[c] = qb; lr[c] = rb; lq[c] = qb; ll[c] = sl;
            kb_put(nodes, n_nodes, root, pos, c);
            joined = c;
        }
        hit_chain[h] = joined;
    }
    // __kb_traverse: in-order, which gives bwa's chain order
    int* rank = crank + h0;
    int stack_x[32], stack_i[32], sp = 0, k = 0;
    if (nc > 0) { stack_x[0] = root; stack_i[0] = 0; sp = 1; }
    while (sp > 0) {
        int x = stack_x[sp - 1], i = stack_i[sp - 1];
        const KbNode* nd = nodes + x;
        if (i > nd->n) { --sp; continue; }
        if (nd->internal && i >= 0 && stack_i[sp - 1] >= 0) {
            // descend into child i first, then come back for key i
            stack_i[sp - 1] = -(i + 1);
            stack_x[sp] = nd->ptr[i]; stack_i[sp] = 0; ++sp;
            continue;
        }
        if (i < 0) i = -i - 1;  // back from child i
        if (i < nd->n) rank[nd->key[i]] = k++;
        stack_i[sp - 1] = i + 1;
    }
    n_chains[r] = nc;
}

// ------------------------------------------------------------------ chain filtering (mem_chain_flt)

// ksort.h of bwa (ks_introsort with its comb sort and insertion sort), on any element type: bwa's
// sorts are not stable, so ties come out as in bwa only with the same algorithm.
template <typename T, typename Lt>
__device__ void ks_insertsort(T* a, int s, int t, Lt lt) {
    for (int i = s + 1; i < t; ++i)
        for (int j = i; j > s && lt(a[j], a[j - 1]); --j) { T x = a[j]; a[j] = a[j - 1]; a[j - 1] = x; }
}

template <typename T, typename Lt>
__device__ void ks_combsort(int n, T* a, Lt lt) {
    const double shrink_factor = 1.2473309501039786540366528676643;
    int do_swap;
    long long gap = n;
    do {
        if (gap > 2) {
            gap = (long long)(gap / shrink_factor);
            if (gap == 9 || gap == 10) gap = 11;
        }
        do_swap = 0;
        for (long long i = 0; i < n - gap; ++i) {
            long long j = i + gap;
            if (lt(a[j], a[i])) { T x = a[i]; a[i] = a[j]; a[j] = x; do_swap = 1; }
        }
    } while (do_swap || gap > 2);
    if (gap != 1) ks_insertsort(a, 0, n, lt);
}

#define KS_STACK 128
template <typename T, typename Lt>
__device__ void ks_introsort(int n, T* a, Lt lt) {
    if (n < 1) return;
    if (n == 2) {
        if (lt(a[1], a[0])) { T x = a[0]; a[0] = a[1]; a[1] = x; }
        return;
    }
    int d;
    for (d = 2; (1ul << d) < (unsigned long)n; ++d);
    int st_l[KS_STACK], st_r[KS_STACK], st_d[KS_STACK], top = 0;
    int s = 0, t = n - 1;
    d <<= 1;
    for (;;) {
        if (s < t) {
            if (--d == 0) {
                ks_combsort(t - s + 1, a + s, lt);
                t = s;
                continue;
            }
            int i = s, j = t, k = i + ((j - i) >> 1) + 1;
            if (lt(a[k], a[i])) {
                if (lt(a[k], a[j])) k = j;
            } else k = lt(a[j], a[i]) ? i : j;
            T rp = a[k];
            if (k != t) { T x = a[k]; a[k] = a[t]; a[t] = x; }
            for (;;) {
                do ++i; while (lt(a[i], rp));
                do --j; while (i <= j && lt(rp, a[j]));
                if (j <= i) break;
                T x = a[i]; a[i] = a[j]; a[j] = x;
            }
            { T x = a[i]; a[i] = a[t]; a[t] = x; }
            if (i - s > t - i) {
                if (i - s > 16) { st_l[top] = s; st_r[top] = i - 1; st_d[top] = d; ++top; }
                s = t - i > 16 ? i + 1 : t;
            } else {
                if (t - i > 16) { st_l[top] = i + 1; st_r[top] = t; st_d[top] = d; ++top; }
                t = i - s > 16 ? i - 1 : s;
            }
        } else {
            if (top == 0) {
                ks_insertsort(a, 0, n, lt);
                return;
            }
            --top; s = st_l[top]; t = st_r[top]; d = st_d[top];
        }
    }
}

// mem_chain_weight: the bases of the read and of the reference the seeds cover, the smaller
__device__ int chain_weight(const long long* rbeg, const int* qbeg, const int* len, long long s0, long long s1) {
    long long end = 0;
    int w = 0;
    for (long long j = s0; j < s1; ++j) {
        if (qbeg[j] >= end) w += len[j];
        else if (qbeg[j] + len[j] > end) w += (int)(qbeg[j] + len[j] - end);
        end = end > qbeg[j] + len[j] ? end : qbeg[j] + len[j];
    }
    int tmp = w;
    w = 0;
    end = 0;
    for (long long j = s0; j < s1; ++j) {
        if (rbeg[j] >= end) w += len[j];
        else if (rbeg[j] + len[j] > end) w += (int)(rbeg[j] + len[j] - end);
        end = end > rbeg[j] + len[j] ? end : rbeg[j] + len[j];
    }
    w = w < tmp ? w : tmp;
    return w < 1 << 30 ? w : (1 << 30) - 1;
}

// mem_chain_flt, one warp per read. Chains of read r: cstart[r] : cstart[r+1], in bwa's order.
// Scratch per chain: w, order (sorted positions), kept, first, kept list, and per sorted position the
// begin, end, weight and ALT flag. Output: sel[cstart[r] + k], the k-th chain left (index within the
// read), its weight and kept; n_sel[r]. The sort runs on lane 0; the lanes share the rest. In the
// pairwise loop, bwa stops at the first kept chain that drops chain i: the lanes test 32 kept chains
// at a time and keep the effects of those before the first such chain, as bwa's loop does.
extern "C" __global__ void filter_chains(int n_reads, const long long* cstart, const long long* seed_start,
                                         const long long* srbeg, const int* sqbeg, const int* slen,
                                         const unsigned char* is_alt, int min_chain_weight, float mask_level,
                                         float drop_ratio, int min_seed_len, int max_chain_gap,
                                         int max_chain_extend, int* w_all, int* order_all, int* kept_all,
                                         int* first_all, int* list_all, int* beg_all, int* end_all, int* ws_all,
                                         unsigned char* alt_all, int* sel, int* sel_w, int* sel_kept, int* n_sel) {
    long long gw = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (gw >= n_reads) return;  // whole warps leave together
    int r = (int)gw;
    long long c0 = cstart[r];
    int n = (int)(cstart[r + 1] - c0);
    int *w = w_all + c0, *a = order_all + c0, *kept = kept_all + c0, *first = first_all + c0, *chains = list_all + c0;
    int *beg = beg_all + c0, *end = end_all + c0, *ws = ws_all + c0;
    unsigned char* alt = alt_all + c0;
    if (lane == 0) n_sel[r] = 0;
    if (n == 0) return;
    for (int i = lane; i < n; i += 32)
        w[i] = chain_weight(srbeg, sqbeg, slen, seed_start[c0 + i], seed_start[c0 + i + 1]);
    __syncwarp();
    if (lane == 0) {
        int k = 0;
        for (int i = 0; i < n; ++i)
            if (w[i] >= min_chain_weight) a[k++] = i;
        ks_introsort(k, a, [w](int x, int y) { return w[x] > w[y]; });  // KSORT_INIT(mem_flt, ...)
        chains[0] = k;  // pass the count through memory
    }
    __syncwarp();
    n = chains[0];
    if (n == 0) return;
    for (int i = lane; i < n; i += 32) {
        int ci = a[i];
        long long s0 = seed_start[c0 + ci], s1 = seed_start[c0 + ci + 1];
        beg[i] = sqbeg[s0];
        end[i] = sqbeg[s1 - 1] + slen[s1 - 1];
        ws[i] = w[ci];
        alt[i] = is_alt[c0 + ci];
        kept[i] = 0;
        first[i] = -1;
    }
    __syncwarp();
    if (lane == 0) { kept[0] = 3; chains[0] = 0; }
    __syncwarp();
    int n_kept = 1;
    for (int i = 1; i < n; ++i) {
        int beg_i = beg[i], end_i = end[i], li = end_i - beg_i, wi = ws[i];
        unsigned char alt_i = alt[i];
        int large_ovlp = 0, dropped = 0;
        for (int k0 = 0; k0 < n_kept && !dropped; k0 += 32) {
            int kk = k0 + lane, j = -1;
            bool sig = false, drop = false;
            if (kk < n_kept) {
                j = chains[kk];
                int beg_j = beg[j], end_j = end[j];
                int b_max = beg_j > beg_i ? beg_j : beg_i;
                int e_min = end_j < end_i ? end_j : end_i;
                if (e_min > b_max && (!alt[j] || alt_i)) {
                    int lj = end_j - beg_j;
                    int min_l = li < lj ? li : lj;
                    if ((float)(e_min - b_max) >= (float)min_l * mask_level && min_l < max_chain_gap) {
                        sig = true;
                        drop = (float)wi < (float)ws[j] * drop_ratio && ws[j] - wi >= min_seed_len << 1;
                    }
                }
            }
            unsigned dmask = __ballot_sync(0xffffffffu, drop);
            int stop = dmask ? __ffs(dmask) - 1 : 32;  // the lanes before the first drop, and that lane
            bool live = sig && lane <= stop;
            if (live && first[j] < 0) first[j] = i;  // distinct j per lane
            if (__ballot_sync(0xffffffffu, live)) large_ovlp = 1;
            if (dmask) dropped = 1;
        }
        __syncwarp();
        if (!dropped) {
            if (lane == 0) { chains[n_kept] = i; kept[i] = large_ovlp ? 2 : 3; }
            ++n_kept;
        }
        __syncwarp();
    }
    if (lane == 0) {
        for (int i = 0; i < n_kept; ++i)
            if (first[chains[i]] >= 0) kept[first[chains[i]]] = 1;
        int i, k;
        for (i = k = 0; i < n; ++i) {
            if (kept[i] == 0 || kept[i] == 3) continue;
            if (++k >= max_chain_extend) break;
        }
        for (; i < n; ++i)
            if (kept[i] < 3) kept[i] = 0;
        for (i = k = 0; i < n; ++i) {
            if (kept[i] == 0) continue;
            sel[c0 + k] = a[i]; sel_w[c0 + k] = w[a[i]]; sel_kept[c0 + k] = kept[i];
            ++k;
        }
        n_sel[r] = k;
    }
}

// ------------------------------------------------------------------ seed extension (mem_chain2aln)

struct Opt {
    signed char mat[30];  // bwa_fill_scmat; a query '-' (code 5) reads mat[t * 5 + 5] as bwa does
    int a, o_del, e_del, o_ins, e_ins, w, pen_clip5, pen_clip3, zdrop;
};

__device__ __forceinline__ int get_pac(const unsigned char* pac, long long l) {
    return (pac[l >> 2] >> ((~l & 3) << 1)) & 3;
}

// The base at forward-reverse coordinate pos (bns_get_seq)
__device__ __forceinline__ int ref_base(const unsigned char* pac, long long l_pac, long long pos) {
    return pos < l_pac ? get_pac(pac, pos) : 3 - get_pac(pac, (l_pac << 1) - 1 - pos);
}

// (int)((double)(qlen * a - o) / e + 1.) as integers: equal for x >= 0, and both at most 1 (clamped to 1) for x < 0
__device__ int cal_max_gap(const Opt& o, int qlen) {
    int l_del = (qlen * o.a - o.o_del) / o.e_del + 1;
    int l_ins = (qlen * o.a - o.o_ins) / o.e_ins + 1;
    int l = l_del > l_ins ? l_del : l_ins;
    l = l > 1 ? l : 1;
    return l < o.w << 1 ? l : o.w << 1;
}

__device__ __forceinline__ long long warp_min_ll(long long v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        long long u = __shfl_xor_sync(0xffffffffu, v, d);
        v = v < u ? v : u;
    }
    return v;
}

__device__ __forceinline__ long long warp_max_ll(long long v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        long long u = __shfl_xor_sync(0xffffffffu, v, d);
        v = v > u ? v : u;
    }
    return v;
}

// --- ksw_extend2 for one warp. The row of the DP (eh of ksw.c), the query and the reference rows sit
// in this warp's shared memory; the lanes cover the band 32 columns at a time. Within a row of
// ksw_extend2, M and E depend only on the previous row, and F only on M:
// F(j) = max over k in [beg, j) of max(M(k) - oe_ins, 0) - (j - 1 - k) * e_ins, a max-plus prefix
// scan. The band (beg, end), the row maximum and its last position, gscore, the Z-drop and the
// early stops are then the same quantities as in ksw.c, computed with warp votes.
#define NEG (-(1 << 29))

struct WarpDp {           // this warp's shared memory
    unsigned char* tref;  // reference rows
    int *eh_h, *eh_e;     // MAX_LEN + 1 each
    signed char* qp;      // query profile: the score of each query base against reference base t at t * MAX_LEN
};

// A row of ksw_extend2_warp past 32 columns: lane l runs the columns [beg + l * C, ...) in order. F comes from a
// max-plus prefix scan of the lanes' maxima of T(k) + k * e_ins.
__device__ __forceinline__ void ext_row_any(int C, int beg, int end, const signed char* qrow, int q_step, int* eh_h,
                                            int* eh_e, int oe_ins, int oe_del, int e_ins, int e_del, int h1_0,
                                            int* _h_last, int* _m, int* _mj, int* _first_nz, int* _last_nz) {
    const unsigned FULL = 0xffffffffu;
    int lane = threadIdx.x & 31;
    int h_last, m, mj, first_nz, last_nz;
    int a = beg + lane * C, b = a + C < end ? a + C : end;
    int incl = NEG;  // max of T(k) + k * e_ins over the lane's columns
#pragma unroll 1
    for (int j = a; j < b; ++j) {
        int eh = eh_h[j];
        int M = eh ? eh + qrow[q_step * j] : 0;
        int T = M - oe_ins;
        T = T > 0 ? T : 0;
        int v = T + j * e_ins;
        incl = incl > v ? incl : v;
    }
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int v = __shfl_up_sync(FULL, incl, d);
        if (lane >= d) incl = incl > v ? incl : v;
    }
    int P = __shfl_up_sync(FULL, incl, 1);
    if (lane == 0) P = NEG;
    int f = P == NEG ? 0 : P - (a - 1) * e_ins;  // F(i, a)
    int hprev = 0, key = -1, fz = end, lz = -1, e_a = 0;
#pragma unroll 1
    for (int j = a; j < b; ++j) {
        int eh = eh_h[j], ee = eh_e[j];
        int M = eh ? eh + qrow[q_step * j] : 0;
        int h = M > ee ? M : ee;
        h = h > f ? h : f;
        int t = M - oe_del;
        t = t > 0 ? t : 0;
        int e = ee - e_del;
        e = e > t ? e : t;
        eh_e[j] = e;  // E(i + 1, j)
        if (j > a) {
            eh_h[j] = hprev;  // eh[j].h becomes H(i, j - 1)
            if (hprev | e) {
                fz = fz < j ? fz : j;
                lz = j;
            }
        } else e_a = e;
        int k = h << 10 | j;  // the max, then the last column holding it
        key = key > k ? key : k;
        t = M - oe_ins;
        t = t > 0 ? t : 0;
        f -= e_ins;
        f = f > t ? f : t;
        hprev = h;
    }
    int hp = __shfl_up_sync(FULL, hprev, 1);  // H(i, a - 1)
    if (lane == 0) hp = h1_0;
    if (a < b) {
        eh_h[a] = hp;
        if (hp | e_a) {
            fz = a;
            lz = lz > a ? lz : a;
        }
    }
    key = __reduce_max_sync(FULL, key);
    first_nz = __reduce_min_sync(FULL, fz);
    last_nz = __reduce_max_sync(FULL, lz);
    unsigned own = __ballot_sync(FULL, a < b && b == end);  // the lane holding column end - 1
    h_last = __shfl_sync(FULL, hprev, __ffs(own) - 1);
    m = key < 0 ? 0 : key >> 10;
    mj = key < 0 ? -1 : (key & 1023);

    *_h_last = h_last; *_m = m; *_mj = mj; *_first_nz = first_nz; *_last_nz = last_nz;
}

// ext_row_any for C = CC known at compile time: the loops unroll, the loads of a lane's columns issue together,
// and M stays in registers between the two passes
template <int CC>
__device__ __forceinline__ void ext_row(int beg, int end, const signed char* qrow, int q_step, int* eh_h, int* eh_e,
                                        int oe_ins, int oe_del, int e_ins, int e_del, int h1_0, int* _h_last, int* _m,
                                        int* _mj, int* _first_nz, int* _last_nz) {
    const unsigned FULL = 0xffffffffu;
    int lane = threadIdx.x & 31;
    int a = beg + lane * CC, b = a + CC < end ? a + CC : end;
    int Mv[CC], Ev[CC];
    int incl = NEG;  // max of T(k) + k * e_ins over the lane's columns
#pragma unroll
    for (int c = 0; c < CC; ++c) {
        int j = a + c;
        int eh = 0, ee = 0, q = 0;
        if (j < b) { eh = eh_h[j]; ee = eh_e[j]; q = qrow[q_step * j]; }
        int M = eh ? eh + q : 0;
        Mv[c] = M; Ev[c] = ee;
        int T = M - oe_ins;
        T = T > 0 ? T : 0;
        int v = j < b ? T + j * e_ins : NEG;
        incl = incl > v ? incl : v;
    }
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int v = __shfl_up_sync(FULL, incl, d);
        if (lane >= d) incl = incl > v ? incl : v;
    }
    int P = __shfl_up_sync(FULL, incl, 1);
    if (lane == 0) P = NEG;
    int f = P == NEG ? 0 : P - (a - 1) * e_ins;  // F(i, a)
    int hprev = 0, key = -1, fz = end, lz = -1, e_a = 0;
#pragma unroll
    for (int c = 0; c < CC; ++c) {
        int j = a + c;
        if (j < b) {
            int ee = Ev[c], M = Mv[c];
            int h = M > ee ? M : ee;
            h = h > f ? h : f;
            int t = M - oe_del;
            t = t > 0 ? t : 0;
            int e = ee - e_del;
            e = e > t ? e : t;
            eh_e[j] = e;  // E(i + 1, j)
            if (c > 0) {
                eh_h[j] = hprev;  // eh[j].h becomes H(i, j - 1)
                if (hprev | e) {
                    fz = fz < j ? fz : j;
                    lz = j;
                }
            } else e_a = e;
            int k = h << 10 | j;  // the max, then the last column holding it
            key = key > k ? key : k;
            t = M - oe_ins;
            t = t > 0 ? t : 0;
            f -= e_ins;
            f = f > t ? f : t;
            hprev = h;
        }
    }
    int hp = __shfl_up_sync(FULL, hprev, 1);  // H(i, a - 1)
    if (lane == 0) hp = h1_0;
    if (a < b) {
        eh_h[a] = hp;
        if (hp | e_a) {
            fz = a;
            lz = lz > a ? lz : a;
        }
    }
    key = __reduce_max_sync(FULL, key);
    *_first_nz = __reduce_min_sync(FULL, fz);
    *_last_nz = __reduce_max_sync(FULL, lz);
    unsigned own = __ballot_sync(FULL, a < b && b == end);  // the lane holding column end - 1
    *_h_last = __shfl_sync(FULL, hprev, __ffs(own) - 1);
    *_m = key < 0 ? 0 : key >> 10;
    *_mj = key < 0 ? -1 : (key & 1023);
}

// qp: the query profile of the read (WarpDp.qp); the query of the DP is read position q0 + q_step * j.
// mat_max: the largest score of the matrix.
__device__ int ksw_extend2_warp(int qlen, int q0, int q_step, int tlen, const unsigned char* pac, long long l_pac,
                                long long t0, int t_step, const Opt& o, int mat_max, int w, int end_bonus, int h0,
                                int* _qle, int* _tle, int* _gtle, int* _gscore, int* _max_off, const WarpDp& sh) {
    const unsigned FULL = 0xffffffffu;
    int lane = threadIdx.x & 31;
    int oe_del = o.o_del + o.e_del, oe_ins = o.o_ins + o.e_ins, e_del = o.e_del, e_ins = o.e_ins;
    // (int)((double)x / e + 1.) as integers, as in cal_max_gap
    int max_ins = (qlen * mat_max + end_bonus - o.o_ins) / e_ins + 1;
    max_ins = max_ins > 1 ? max_ins : 1;
    w = w < max_ins ? w : max_ins;
    int max_del = (qlen * mat_max + end_bonus - o.o_del) / e_del + 1;
    max_del = max_del > 1 ? max_del : 1;
    w = w < max_del ? w : max_del;
    // the rows that can run: from row qlen + w on the band is empty and the loop stops
    int rows = tlen < qlen + w + 1 ? tlen : qlen + w + 1;
    int* eh_h = sh.eh_h;
    int* eh_e = sh.eh_e;
    int v1 = h0 > oe_ins ? h0 - oe_ins : 0;
    for (int j = lane; j <= qlen; j += 32) {
        // the first row: eh[0] = h0, eh[1] = v1, then minus e_ins while the previous is above e_ins
        eh_h[j] = j == 0 ? h0 : j == 1 ? v1 : v1 > (j - 1) * e_ins ? v1 - (j - 1) * e_ins : 0;
        eh_e[j] = 0;
    }
    for (int i0 = 0; i0 < rows; i0 += 128) {  // four loads in flight per lane
        unsigned char b[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = i0 + 32 * k + lane;
            b[k] = i < rows ? (unsigned char)ref_base(pac, l_pac, t0 + (long long)t_step * i) : 0;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = i0 + 32 * k + lane;
            if (i < rows) sh.tref[i] = b[k];
        }
    }
    __syncwarp();
    int max = h0;
    int max_i = -1, max_j = -1, max_ie = -1, gscore = -1, max_off = 0;
    int beg = 0, end = qlen;
    for (int i = 0; i < rows; ++i) {
        const signed char* qrow = sh.qp + sh.tref[i] * MAX_LEN + q0;  // the score of column j: qrow[q_step * j]
        if (beg < i - w) beg = i - w;
        if (end > i + w + 1) end = i + w + 1;
        if (end > qlen) end = qlen;
        int h1_0 = 0;
        if (beg == 0) {
            h1_0 = h0 - (o.o_del + e_del * (i + 1));
            if (h1_0 < 0) h1_0 = 0;
        }
        // h_last: h1 after the row of ksw.c, H(i, end - 1), or h1_0 when the band is empty
        int h_last = h1_0, m = 0, mj = -1;
        int first_nz = end, last_nz = -1;  // the non-zero cells written in [beg, end), for the next band
        if (beg < end && end - beg <= 32) {  // one column per lane
            int j = beg + lane;
            bool in = j < end;
            int eh = in ? eh_h[j] : 0, ee = in ? eh_e[j] : 0;
            int M = eh ? eh + qrow[q_step * j] : 0;
            int T = M - oe_ins;
            T = T > 0 ? T : 0;
            int incl = in ? T + j * e_ins : NEG;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int v = __shfl_up_sync(FULL, incl, d);
                if (lane >= d) incl = incl > v ? incl : v;
            }
            int P = __shfl_up_sync(FULL, incl, 1);
            if (lane == 0) P = NEG;
            int F = P == NEG ? 0 : P - (j - 1) * e_ins;
            int h = M > ee ? M : ee;
            h = h > F ? h : F;
            int t = M - oe_del;
            t = t > 0 ? t : 0;
            int e = ee - e_del;
            e = e > t ? e : t;
            int hp = __shfl_up_sync(FULL, h, 1);
            if (lane == 0) hp = h1_0;
            if (in) { eh_h[j] = hp; eh_e[j] = e; }
            int key = __reduce_max_sync(FULL, in ? h << 10 | j : -1);
            unsigned nz = __ballot_sync(FULL, in && (hp | e));
            if (nz) {
                first_nz = beg + __ffs(nz) - 1;
                last_nz = beg + 31 - __clz(nz);
            }
            h_last = __shfl_sync(FULL, h, end - 1 - beg);
            m = key < 0 ? 0 : key >> 10;
            mj = key < 0 ? -1 : (key & 1023);
        } else if (beg < end) {
            // each lane runs the columns [a, b), C of them, in order; the row is compiled for each C
            int C = (end - beg + 31) >> 5;
#define EXT_ROW(CC) ext_row<CC>(beg, end, qrow, q_step, eh_h, eh_e, oe_ins, oe_del, e_ins, e_del, h1_0, &h_last, \
                                &m, &mj, &first_nz, &last_nz)
            switch (C) {
            case 2: EXT_ROW(2); break;
            case 3: EXT_ROW(3); break;
            case 4: EXT_ROW(4); break;
            case 5: EXT_ROW(5); break;
            case 6: EXT_ROW(6); break;
            case 7: EXT_ROW(7); break;
            case 8: EXT_ROW(8); break;
            default: ext_row_any(C, beg, end, qrow, q_step, eh_h, eh_e, oe_ins, oe_del, e_ins, e_del, h1_0, &h_last,
                                 &m, &mj, &first_nz, &last_nz);
            }
#undef EXT_ROW
        }
        __syncwarp();
        if (lane == 0) { eh_h[end] = h_last; eh_e[end] = 0; }
        __syncwarp();
        int jj = beg < end ? end : beg;  // j after the loop of ksw.c
        if (jj == qlen) {
            max_ie = gscore > h_last ? max_ie : i;
            gscore = gscore > h_last ? gscore : h_last;
        }
        if (m == 0) break;
        if (m > max) {
            max = m; max_i = i; max_j = mj;
            int d = mj - i < 0 ? i - mj : mj - i;
            max_off = max_off > d ? max_off : d;
        } else if (o.zdrop > 0) {
            if (i - max_i > mj - max_j) {
                if (max - m - ((i - max_i) - (mj - max_j)) * e_del > o.zdrop) break;
            } else {
                if (max - m - ((mj - max_j) - (i - max_i)) * e_ins > o.zdrop) break;
            }
        }
        // the next band: from the first non-zero cell in [beg, end), to two past the last in [beg', end];
        // cell end holds (h_last, 0)
        int nb = first_nz;
        int lj = h_last != 0 ? end : last_nz >= 0 ? last_nz : nb - 1;
        beg = nb;
        end = lj + 2 < qlen ? lj + 2 : qlen;
    }
    __syncwarp();  // the shared buffers are reused by the next call
    *_qle = max_j + 1; *_tle = max_i + 1; *_gtle = max_ie + 1; *_gscore = gscore; *_max_off = max_off;
    return max;
}

// One alignment region (mem_alnreg_t, the fields set by mem_chain2aln), as columns
struct Regs {
    long long *rb, *re;
    int *qb, *qe, *rid, *score, *truesc, *w, *seedcov, *seedlen0, *chain;
    float* frac_rep;
};

#define MAX_BAND_TRY 2

// mem_chain2aln (bwamem.c) over all chains of a read, one warp per read: the lanes run the same steps,
// share the DP of ksw_extend2 (ksw_extend2_warp), and lane 0 writes. Chains of read r: cstart[r] :
// cstart[r+1]; seeds of chain c: seed_start[c] : seed_start[c+1]. Regions of read r go to slots
// rstart[r] ... (as many as its seeds at most); n_reg[r] counts them. srt: scratch, one per seed.
// A one-thread-per-read version (git history) ran 4x slower on 150 bp reads: the DPs of the 32
// reads of a warp differ in size, and the DP row sat in local memory. Chains of read r:
// cstart[r] : cstart[r+1]; seeds of chain c: seed_start[c] : seed_start[c+1]. Regions of read r go
// to slots rstart[r] ... (as many as its seeds at most); n_reg[r] counts them. srt: scratch, one per seed.
// at most 64 registers (blocks of 64 threads, 16 per SM): more warps per SM hide the latency of each DP row
extern "C" __global__ void __launch_bounds__(64, 16)
extend_chains_warp(int n_reads, const unsigned char* seqs, const long long* off,
                                         const int* lens, const long long* cstart, const int* crid,
                                         const float* cfrac, const long long* seed_start, const long long* srbeg,
                                         const int* sqbeg, const int* slen, const unsigned char* pac,
                                         long long l_pac, const long long* ctg_off, const long long* ctg_len,
                                         int n_ctg, const signed char* mat, const int* iopt,
                                         unsigned long long* srt_all, const long long* rstart, long long* o_rb,
                                         long long* o_re, int* o_qb, int* o_qe, int* o_rid, int* o_score,
                                         int* o_truesc, int* o_w, int* o_seedcov, int* o_seedlen0, int* o_chain,
                                         float* o_frac_rep, int* n_reg, int ref_cap, const int* order) {
    extern __shared__ __align__(16) unsigned char shared_all[];
    // this warp's shared memory: reference rows, the DP row (eh), the query
    unsigned char* base = shared_all + (threadIdx.x >> 5) * (ref_cap + 8 * (MAX_LEN + 1) + 4 * MAX_LEN + 16);
    WarpDp tref;
    tref.tref = base;
    tref.eh_h = (int*)(base + ref_cap);
    tref.eh_e = tref.eh_h + MAX_LEN + 1;
    tref.qp = (signed char*)(tref.eh_e + MAX_LEN + 1);
    long long gw = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (gw >= n_reads) return;  // whole warps
    int r = order[gw];
    Opt o;
    for (int i = 0; i < 30; ++i) o.mat[i] = i < 25 ? mat[i] : 0;
    o.a = iopt[0]; o.o_del = iopt[1]; o.e_del = iopt[2]; o.o_ins = iopt[3]; o.e_ins = iopt[4];
    o.w = iopt[5]; o.pen_clip5 = iopt[6]; o.pen_clip3 = iopt[7]; o.zdrop = iopt[8];
    int mat_max = 0;
    for (int i = 0; i < 25; ++i) mat_max = mat_max > o.mat[i] ? mat_max : o.mat[i];
    Regs out;
    out.rb = o_rb; out.re = o_re; out.qb = o_qb; out.qe = o_qe; out.rid = o_rid; out.score = o_score;
    out.truesc = o_truesc; out.w = o_w; out.seedcov = o_seedcov; out.seedlen0 = o_seedlen0;
    out.chain = o_chain; out.frac_rep = o_frac_rep;
    const unsigned char* query = seqs + off[r];
    int l_query = lens[r];
    long long r0 = rstart[r];
    for (int x = lane; x < l_query; x += 32) {  // the query profile of the read
        int cq = query[x];
        for (int t = 0; t < 4; ++t) tref.qp[t * MAX_LEN + x] = o.mat[t * 5 + cq];
    }
    __syncwarp();
    int nreg = 0;
    for (long long c = cstart[r]; c < cstart[r + 1]; ++c) {
        long long s0 = seed_start[c];
        int n = (int)(seed_start[c + 1] - s0);
        if (n == 0) continue;
        const long long* rbeg = srbeg + s0;
        const int* qbeg = sqbeg + s0;
        const int* len = slen + s0;
        // the max possible span
        long long rmax0 = l_pac << 1, rmax1 = 0;
        for (int i = lane; i < n; i += 32) {
            long long b = rbeg[i] - (qbeg[i] + cal_max_gap(o, qbeg[i]));
            int rest = l_query - qbeg[i] - len[i];
            long long e = rbeg[i] + len[i] + (rest + cal_max_gap(o, rest));
            rmax0 = rmax0 < b ? rmax0 : b;
            rmax1 = rmax1 > e ? rmax1 : e;
        }
        rmax0 = warp_min_ll(rmax0);
        rmax1 = warp_max_ll(rmax1);
        rmax0 = rmax0 > 0 ? rmax0 : 0;
        rmax1 = rmax1 < l_pac << 1 ? rmax1 : l_pac << 1;
        if (rmax0 < l_pac && l_pac < rmax1) {
            if (rbeg[0] < l_pac) rmax1 = l_pac;
            else rmax0 = l_pac;
        }
        {  // bns_fetch_seq: clip to the contig of the first seed, which is the chain's (chain_reads takes it from the
           // first seed with intv2rid)
            long long mid = rbeg[0];
            int is_rev = mid >= l_pac;
            int rid = crid[c];
            long long far_beg = ctg_off[rid], far_end = far_beg + ctg_len[rid];
            if (is_rev) {
                long long t = far_beg;
                far_beg = (l_pac << 1) - far_end;
                far_end = (l_pac << 1) - t;
            }
            rmax0 = rmax0 > far_beg ? rmax0 : far_beg;
            rmax1 = rmax1 < far_end ? rmax1 : far_end;
        }
        // seeds by score (= length here), then index: srt = score << 32 | i, sorted ascending (keys are
        // distinct, so the rank of each key is its slot)
        unsigned long long* srt = srt_all + s0;
        if (n <= 32) {  // ranks by shuffles
            unsigned long long v = lane < n ? (unsigned long long)len[lane] << 32 | (unsigned)lane : ~0ull;
            int rk = 0;
            for (int j = 0; j < n; ++j) rk += __shfl_sync(0xffffffffu, v, j) < v;
            if (lane < n) srt[rk] = v;
        } else {  // a bitonic network on srt (ascending comparators only; past n counts as the largest)
            for (int i = lane; i < n; i += 32) srt[i] = (unsigned long long)len[i] << 32 | (unsigned)i;
            __syncwarp();
            int N = 1;
            while (N < n) N <<= 1;
            for (int k = 2; k <= N; k <<= 1)
                for (int j = k >> 1; j > 0; j >>= 1) {
                    bool mirror = j == k >> 1;
                    for (int cc = lane; cc < N >> 1; cc += 32) {
                        int i0 = ((cc & ~(j - 1)) << 1) | (cc & (j - 1)), i1 = mirror ? i0 ^ (k - 1) : i0 + j;
                        if (i1 < n) {
                            unsigned long long x0 = srt[i0], x1 = srt[i1];
                            if (x1 < x0) { srt[i0] = x1; srt[i1] = x0; }
                        }
                    }
                    __syncwarp();
                }
        }
        __syncwarp();
        for (int k = n - 1; k >= 0; --k) {
            int si = (int)(unsigned)srt[k];
            long long s_rbeg = rbeg[si];
            int s_qbeg = qbeg[si], s_len = len[si];
            int i;
            // test whether extension has been made before: bwa stops at the first region that (almost)
            // contains the seed, only whether there is one matters
            bool covered = false;
            for (int i0 = 0; i0 < nreg && !covered; i0 += 32) {
                i = i0 + lane;
                bool h = false;
                if (i < nreg) {
                    long long p = r0 + i;
                    long long prb = out.rb[p], pre = out.re[p];
                    int pqb = out.qb[p], pqe = out.qe[p], pw = out.w[p];
                    if (s_rbeg >= prb && s_rbeg + s_len <= pre && s_qbeg >= pqb && s_qbeg + s_len <= pqe &&
                        !(s_len - out.seedlen0[p] > .1 * l_query)) {
                        int qd = s_qbeg - pqb;
                        long long rd = s_rbeg - prb;
                        int max_gap = cal_max_gap(o, (int)(qd < rd ? qd : rd));
                        int w = max_gap < pw ? max_gap : pw;
                        h = qd - rd < w && rd - qd < w;
                        if (!h) {
                            qd = pqe - (s_qbeg + s_len);
                            rd = pre - (s_rbeg + s_len);
                            max_gap = cal_max_gap(o, (int)(qd < rd ? qd : rd));
                            w = max_gap < pw ? max_gap : pw;
                            h = qd - rd < w && rd - qd < w;
                        }
                    }
                }
                covered = __any_sync(0xffffffffu, h);
            }
            if (covered) {  // (almost) contained in an existing alignment: is there an overlapping seed?
                bool found = false;
                for (int i0 = k + 1; i0 < n && !found; i0 += 32) {
                    i = i0 + lane;
                    bool h = false;
                    unsigned long long st = i < n ? srt[i] : 0;
                    if (st != 0) {
                        int ti = (int)(unsigned)st;
                        long long t_rbeg = rbeg[ti];
                        int t_qbeg = qbeg[ti], t_len = len[ti];
                        if (!(t_len < s_len * .95))
                            h = (s_qbeg <= t_qbeg && s_qbeg + s_len - t_qbeg >= s_len >> 2 &&
                                 t_qbeg - s_qbeg != t_rbeg - s_rbeg) ||
                                (t_qbeg <= s_qbeg && t_qbeg + t_len - s_qbeg >= s_len >> 2 &&
                                 s_qbeg - t_qbeg != s_rbeg - t_rbeg);
                    }
                    found = __any_sync(0xffffffffu, h);
                }
                if (!found) {
                    __syncwarp();
                    if (lane == 0) srt[k] = 0;  // extension not performed
                    __syncwarp();
                    continue;
                }
            }
            long long p = r0 + nreg++;
            int aw0 = o.w, aw1 = o.w, score = -1, truesc = -1;
            long long a_rb, a_re;
            int a_qb, a_qe, qle, tle, gtle, gscore, max_off;
            if (s_qbeg) {  // left extension
                int tlen = (int)(s_rbeg - rmax0);
                for (i = 0; i < MAX_BAND_TRY; ++i) {
                    int prev = score;
                    aw0 = o.w << i;
                    score = ksw_extend2_warp(s_qbeg, s_qbeg - 1, -1, tlen, pac, l_pac, s_rbeg - 1, -1, o, mat_max, aw0,
                                             o.pen_clip5, s_len * o.a, &qle, &tle, &gtle, &gscore, &max_off, tref);
                    if (score == prev || max_off < (aw0 >> 1) + (aw0 >> 2)) break;
                }
                if (gscore <= 0 || gscore <= score - o.pen_clip5) {
                    a_qb = s_qbeg - qle; a_rb = s_rbeg - tle; truesc = score;
                } else {
                    a_qb = 0; a_rb = s_rbeg - gtle; truesc = gscore;
                }
            } else {
                score = truesc = s_len * o.a; a_qb = 0; a_rb = s_rbeg;
            }
            if (s_qbeg + s_len != l_query) {  // right extension
                int qe = s_qbeg + s_len, sc0 = score;
                long long re = s_rbeg + s_len - rmax0;
                int tlen = (int)(rmax1 - rmax0 - re);
                for (i = 0; i < MAX_BAND_TRY; ++i) {
                    int prev = score;
                    aw1 = o.w << i;
                    score = ksw_extend2_warp(l_query - qe, qe, 1, tlen, pac, l_pac, rmax0 + re, 1, o, mat_max, aw1,
                                             o.pen_clip3, sc0, &qle, &tle, &gtle, &gscore, &max_off, tref);
                    if (score == prev || max_off < (aw1 >> 1) + (aw1 >> 2)) break;
                }
                if (gscore <= 0 || gscore <= score - o.pen_clip3) {
                    a_qe = qe + qle; a_re = rmax0 + re + tle; truesc += score - sc0;
                } else {
                    a_qe = l_query; a_re = rmax0 + re + gtle; truesc += gscore - sc0;
                }
            } else {
                a_qe = l_query; a_re = s_rbeg + s_len;
            }
            int seedcov = 0;
            for (i = lane; i < n; i += 32)
                if (qbeg[i] >= a_qb && qbeg[i] + len[i] <= a_qe && rbeg[i] >= a_rb && rbeg[i] + len[i] <= a_re)
                    seedcov += len[i];
            seedcov = __reduce_add_sync(0xffffffffu, seedcov);
            if (lane == 0) {
                out.rb[p] = a_rb; out.re[p] = a_re; out.qb[p] = a_qb; out.qe[p] = a_qe;
                out.rid[p] = crid[c]; out.score[p] = score; out.truesc[p] = truesc;
                out.w[p] = aw0 > aw1 ? aw0 : aw1; out.seedcov[p] = seedcov; out.seedlen0[p] = s_len;
                out.frac_rep[p] = cfrac[c]; out.chain[p] = (int)c;
            }
            __syncwarp();
        }
    }
    if (lane == 0) n_reg[r] = nreg;
}

// ------------------------------------------------------------------ regions after extension

// mem_alnreg_t; cubwa.finalize.REG_DTYPE has the same layout
struct Reg {
    long long rb, re;
    int qb, qe, rid, score, truesc, sub, alt_sc, csub, sub_n, w, seedcov, secondary, secondary_all, seedlen0;
    int n_comp, is_alt;
    float frac_rep;
    int pad;
    unsigned long long hash;
};

#define MINUS_INF (-0x40000000)

// ksw_global2 without the backtrack: the score of the banded global alignment of q[0, qlen) and t[0, tlen)
__device__ int ksw_global2_score(int qlen, const unsigned char* q, int tlen, const unsigned char* t, const Opt& o,
                                 int w, int* eh_h, int* eh_e) {
    int oe_del = o.o_del + o.e_del, oe_ins = o.o_ins + o.e_ins;
    eh_h[0] = 0; eh_e[0] = MINUS_INF;
    int j;
    for (j = 1; j <= qlen && j <= w; ++j) { eh_h[j] = -(o.o_ins + o.e_ins * j); eh_e[j] = MINUS_INF; }
    for (; j <= qlen; ++j) eh_h[j] = eh_e[j] = MINUS_INF;
    for (int i = 0; i < tlen; ++i) {
        int f = MINUS_INF, h1, beg, end;
        const signed char* mrow = o.mat + t[i] * 5;
        beg = i > w ? i - w : 0;
        end = i + w + 1 < qlen ? i + w + 1 : qlen;
        h1 = beg == 0 ? -(o.o_del + o.e_del * (i + 1)) : MINUS_INF;
        for (j = beg; j < end; ++j) {
            int h, m = eh_h[j], e = eh_e[j], x;
            eh_h[j] = h1;
            m += mrow[q[j]];
            h = m >= e ? m : e;
            h = h >= f ? h : f;
            h1 = h;
            x = m - oe_del;
            e -= o.e_del;
            e = e > x ? e : x;
            eh_e[j] = e;
            x = m - oe_ins;
            f -= o.e_ins;
            f = f > x ? f : x;
        }
        eh_h[end] = h1; eh_e[end] = MINUS_INF;
    }
    return eh_h[qlen];
}

#define PATCH_CAP (MAX_LEN + 1024)  // reference span of a patch: the merged query and a few band widths

// bwa_gen_cigar2 for the score only (no CIGAR, no NM). qbuf and rbuf: room for l_query and PATCH_CAP bases.
// Returns -1 when the span does not fit in rbuf.
__device__ int gen_cigar_score(const Opt& o, int w_, long long l_pac, const unsigned char* pac, int l_query,
                               const unsigned char* query, long long rb, long long re, unsigned char* qbuf,
                               unsigned char* rbuf, int* eh_h, int* eh_e, int* score) {
    if (l_query <= 0 || rb >= re || (rb < l_pac && re > l_pac)) return 0;  // score left unset, as bwa
    long long rlen = re - rb;
    if (rlen > PATCH_CAP) return -1;
    // bns_get_seq, then both reversed on the reverse strand (indels at the leftmost position)
    int rev = rb >= l_pac;
    for (long long k = 0; k < rlen; ++k) {
        unsigned char b = (unsigned char)ref_base(pac, l_pac, rb + k);
        rbuf[rev ? rlen - 1 - k : k] = b;
    }
    for (int k = 0; k < l_query; ++k) qbuf[rev ? l_query - 1 - k : k] = query[k];
    if (l_query == rlen && w_ == 0) {
        int sc = 0;
        for (int k = 0; k < l_query; ++k) sc += o.mat[rbuf[k] * 5 + qbuf[k]];
        *score = sc;
    } else {
        int max_ins = (int)((double)(((l_query + 1) >> 1) * o.mat[0] - o.o_ins) / o.e_ins + 1.);
        int max_del = (int)((double)(((l_query + 1) >> 1) * o.mat[0] - o.o_del) / o.e_del + 1.);
        int max_gap = max_ins > max_del ? max_ins : max_del;
        max_gap = max_gap > 1 ? max_gap : 1;
        int d = (int)rlen - l_query;
        d = d < 0 ? -d : d;
        int w = (max_gap + d + 1) >> 1;
        w = w < w_ ? w : w_;
        int min_w = d + 3;
        w = w > min_w ? w : min_w;
        *score = ksw_global2_score(l_query, qbuf, (int)rlen, rbuf, o, w, eh_h, eh_e);
    }
    return 1;
}

#define PATCH_MAX_R_BW 0.05f
#define PATCH_MIN_SC_RATIO 0.90f

// mem_patch_reg: the score of a and b merged by a global alignment, 0 if they should not be merged
__device__ int patch_reg(const Opt& o, long long l_pac, const unsigned char* pac, const unsigned char* query,
                         const Reg& a, const Reg& b, int* _w, unsigned char* qbuf, unsigned char* rbuf, int* eh_h,
                         int* eh_e) {
    if (a.rb < l_pac && b.rb >= l_pac) return 0;
    if (a.qb >= b.qb || a.qe >= b.qe || a.re >= b.re) return 0;
    int w = (int)((a.re - b.rb) - (a.qe - b.qb));
    w = w > 0 ? w : -w;
    double r = (double)(a.re - b.rb) / (b.re - a.rb) - (double)(a.qe - b.qb) / (b.qe - a.qb);
    r = r > 0. ? r : -r;
    if (a.re < b.rb || a.qe < b.qb) {
        if (w > o.w << 1 || r >= PATCH_MAX_R_BW) return 0;
    } else if (w > o.w << 2 || r >= PATCH_MAX_R_BW * 2) return 0;
    w += a.w + b.w;
    w = w < o.w << 2 ? w : o.w << 2;
    int score = 0;  // bwa leaves it uninitialised when bwa_gen_cigar2 rejects the span; that cannot happen here
    if (gen_cigar_score(o, w, l_pac, pac, b.qe - a.qb, query + a.qb, a.rb, b.re, qbuf, rbuf, eh_h, eh_e, &score) < 0)
        return -1;
    int q_s = (int)((double)(b.qe - a.qb) / ((b.qe - b.qb) + (a.qe - a.qb)) * (b.score + a.score) + .499);
    int r_s = (int)((double)(b.re - a.rb) / ((b.re - b.rb) + (a.re - a.rb)) * (b.score + a.score) + .499);
    if ((double)score / (q_s > r_s ? q_s : r_s) < PATCH_MIN_SC_RATIO) return 0;
    *_w = w;
    return score;
}

// mem_sort_dedup_patch on a[0, n); query 0 turns patching off (as with bns = pac = query = 0 in bwa)
__device__ int sort_dedup_patch(const Opt& o, int max_chain_gap, float mask_level_redun, long long l_pac,
                                const unsigned char* pac, const unsigned char* query, int n, Reg* a,
                                unsigned char* qbuf, unsigned char* rbuf, int* eh_h, int* eh_e) {
    if (n <= 1) return n;
    ks_introsort(n, a, [](const Reg& x, const Reg& y) { return x.re < y.re; });  // mem_ars2: by end
    for (int i = 0; i < n; ++i) a[i].n_comp = 1;
    for (int i = 1; i < n; ++i) {
        Reg* p = &a[i];
        if (p->rid != a[i - 1].rid || p->rb >= a[i - 1].re + max_chain_gap) continue;
        for (int j = i - 1; j >= 0 && p->rid == a[j].rid && p->rb < a[j].re + max_chain_gap; --j) {
            Reg* q = &a[j];
            if (q->qe == q->qb) continue;  // a[j] has been excluded
            long long orr = q->re - p->rb;
            long long oq = q->qb < p->qb ? q->qe - p->qb : p->qe - q->qb;
            long long mr = q->re - q->rb < p->re - p->rb ? q->re - q->rb : p->re - p->rb;
            long long mq = q->qe - q->qb < p->qe - p->qb ? q->qe - q->qb : p->qe - p->qb;
            int score, w;
            if (orr > mask_level_redun * mr && oq > mask_level_redun * mq) {  // one of the hits is redundant
                if (p->score < q->score) {
                    p->qe = p->qb;
                    break;
                } else q->qe = q->qb;
            } else if (query && q->rb < p->rb &&
                       (score = patch_reg(o, l_pac, pac, query, *q, *p, &w, qbuf, rbuf, eh_h, eh_e)) != 0) {
                if (score < 0) return -1;  // the patch did not fit
                p->n_comp += q->n_comp + 1;
                p->seedcov = p->seedcov > q->seedcov ? p->seedcov : q->seedcov;
                p->sub = p->sub > q->sub ? p->sub : q->sub;
                p->csub = p->csub > q->csub ? p->csub : q->csub;
                p->qb = q->qb; p->rb = q->rb;
                p->truesc = p->score = score;
                p->w = w;
                q->qb = q->qe;
            }
        }
    }
    int m = 0;
    for (int i = 0; i < n; ++i)
        if (a[i].qe > a[i].qb) {
            if (m != i) a[m++] = a[i];
            else ++m;
        }
    n = m;
    ks_introsort(n, a, [](const Reg& x, const Reg& y) {  // mem_ars
        return x.score > y.score || (x.score == y.score && (x.rb < y.rb || (x.rb == y.rb && x.qb < y.qb)));
    });
    for (int i = 1; i < n; ++i)
        if (a[i].score == a[i - 1].score && a[i].rb == a[i - 1].rb && a[i].qb == a[i - 1].qb) a[i].qe = a[i].qb;
    m = 1;
    for (int i = 1; i < n; ++i)
        if (a[i].qe > a[i].qb) {
            if (m != i) a[m++] = a[i];
            else ++m;
        }
    return m;
}

__device__ void load_opt(Opt& o, const signed char* mat, const int* iopt) {
    for (int i = 0; i < 30; ++i) o.mat[i] = i < 25 ? mat[i] : 0;
    o.a = iopt[0]; o.o_del = iopt[1]; o.e_del = iopt[2]; o.o_ins = iopt[3]; o.e_ins = iopt[4];
    o.w = iopt[5]; o.pen_clip5 = iopt[6]; o.pen_clip3 = iopt[7]; o.zdrop = iopt[8];
}

// The end of mem_align1_core for one read per thread: mem_sort_dedup_patch, then ALT marking.
// Regions of read r: regs[rstart[r] : rstart[r] + n_reg[r]]; n_reg[r] is updated. err is set when a
// patch spans more reference than PATCH_CAP.
extern "C" __global__ void dedup_regions(int n_reads, const unsigned char* seqs, const long long* off,
                                         const long long* rstart, int* n_reg, Reg* regs, const unsigned char* pac,
                                         long long l_pac, const unsigned char* ctg_alt, const signed char* mat,
                                         const int* iopt, int max_chain_gap, float mask_level_redun, int* err,
                                         const bool* skip) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_reads || skip[r]) return;  // skipped: dedup_regions_warp
    Opt o;
    load_opt(o, mat, iopt);
    Reg* a = regs + rstart[r];
    int n = n_reg[r];
    int eh_h[MAX_LEN + 2], eh_e[MAX_LEN + 2];
    unsigned char qbuf[MAX_LEN], rbuf[PATCH_CAP];
    n = sort_dedup_patch(o, max_chain_gap, mask_level_redun, l_pac, pac, seqs + off[r], n, a, qbuf, rbuf, eh_h, eh_e);
    if (n < 0) { atomicExch(err, 1); n = 0; }
    for (int i = 0; i < n; ++i)
        if (a[i].rid >= 0 && ctg_alt[a[i].rid]) a[i].is_alt = 1;
    n_reg[r] = n;
}

// ------------------------------------------------------------------ primary hits, records (single end)

__device__ __forceinline__ unsigned long long hash_64(unsigned long long key) {
    key += ~(key << 32);
    key ^= (key >> 22);
    key += ~(key << 13);
    key ^= (key >> 8);
    key += (key << 3);
    key ^= (key >> 15);
    key += ~(key << 27);
    key ^= (key >> 31);
    return key;
}

struct OutOpt {  // the options of the output steps
    int T, max_XA_hits, max_XA_hits_alt, min_seed_len, mapQ_coef_len, flag;
    float drop_ratio, XA_drop_ratio, mask_level;
    double mapQ_coef_fac;
};

#define MEM_F_ALL 0x8
#define MEM_F_SOFTCLIP 0x200
#define MEM_F_KEEP_SUPP_MAPQ 0x1000
#define MEM_F_NO_MULTI 0x10

// mem_mark_primary_se_core; z holds n ints, *zn its size
__device__ void mark_primary_core(const Opt& o, float mask_level, int n, Reg* a, int* z, int* zn) {
    int tmp = o.a + o.mat[1] * -1;  // a + b
    tmp = o.o_del + o.e_del > tmp ? o.o_del + o.e_del : tmp;
    tmp = o.o_ins + o.e_ins > tmp ? o.o_ins + o.e_ins : tmp;
    int nz = 0;
    z[nz++] = 0;
    for (int i = 1; i < n; ++i) {
        int k;
        for (k = 0; k < nz; ++k) {
            int j = z[k];
            int b_max = a[j].qb > a[i].qb ? a[j].qb : a[i].qb;
            int e_min = a[j].qe < a[i].qe ? a[j].qe : a[i].qe;
            if (e_min > b_max) {
                int li = a[i].qe - a[i].qb, lj = a[j].qe - a[j].qb;
                int min_l = li < lj ? li : lj;
                if ((float)(e_min - b_max) >= (float)min_l * mask_level) {
                    if (a[j].sub == 0) a[j].sub = a[i].score;
                    if (a[j].score - a[i].score <= tmp && (a[j].is_alt || !a[i].is_alt)) ++a[j].sub_n;
                    break;
                }
            }
        }
        if (k == nz) z[nz++] = i;
        else a[i].secondary = z[k];
    }
    *zn = nz;
}

__device__ __forceinline__ bool ars_hash_lt(const Reg& x, const Reg& y) {  // mem_ars_hash
    return x.score > y.score ||
           (x.score == y.score && (x.is_alt < y.is_alt || (x.is_alt == y.is_alt && x.hash < y.hash)));
}

__device__ void mark_primary_tail(const Opt& o, float mask_level, int n, int n_pri, Reg* a, int* z);

// mem_mark_primary_se; z: room for n ints. presorted: presort_primary has done the first loop and the sort.
__device__ int mark_primary_se(const Opt& o, float mask_level, int n, Reg* a, long long id, int* z,
                               bool presorted = false) {
    if (n == 0) return 0;
    int n_pri = 0, zn;
    if (presorted) {
        for (int i = 0; i < n; ++i) n_pri += !a[i].is_alt;
    } else {
        for (int i = 0; i < n; ++i) {
            a[i].sub = a[i].alt_sc = 0; a[i].secondary = a[i].secondary_all = -1;
            a[i].hash = hash_64((unsigned long long)(id + i));
            if (!a[i].is_alt) ++n_pri;
        }
        ks_introsort(n, a, ars_hash_lt);
    }
    mark_primary_core(o, mask_level, n, a, z, &zn);
    for (int i = 0; i < n; ++i) {
        Reg* p = &a[i];
        p->secondary_all = i;
        if (!p->is_alt && p->secondary >= 0 && a[p->secondary].is_alt) p->alt_sc = a[p->secondary].score;
    }
    mark_primary_tail(o, mask_level, n, n_pri, a, z);
    return n_pri;
}

// The end of mem_mark_primary_se, from the ALT hits on
__device__ void mark_primary_tail(const Opt& o, float mask_level, int n, int n_pri, Reg* a, int* z) {
    int zn;
    if (n_pri >= 0 && n_pri < n) {
        if (n_pri > 0)
            ks_introsort(n, a, [](const Reg& x, const Reg& y) {  // mem_ars_hash2
                return x.is_alt < y.is_alt ||
                       (x.is_alt == y.is_alt && (x.score > y.score || (x.score == y.score && x.hash < y.hash)));
            });
        for (int i = 0; i < n; ++i) z[a[i].secondary_all] = i;
        for (int i = 0; i < n; ++i) {
            if (a[i].secondary >= 0) {
                a[i].secondary_all = z[a[i].secondary];
                if (a[i].is_alt) a[i].secondary = 0x7fffffff;
            } else a[i].secondary_all = -1;
        }
        if (n_pri > 0) {
            for (int i = 0; i < n_pri; ++i) { a[i].sub = 0; a[i].secondary = -1; }
            mark_primary_core(o, mask_level, n_pri, a, z, &zn);
        }
    } else {
        for (int i = 0; i < n; ++i) a[i].secondary_all = a[i].secondary;
    }
}

// mark_primary_se after presort_primary, by a warp: the scan of the primaries so far (their query spans in zq)
// tests 32 at a time, the per-hit steps run on all lanes. z: room for n ints, zq for n int2.
__device__ int mark_primary_se_warp(const Opt& o, float mask_level, int n, Reg* a, int* z, int2* zq) {
    int lane = threadIdx.x & 31;
    if (n == 0) return 0;
    int n_pri = 0;
    for (int i = lane; i < n; i += 32) n_pri += !a[i].is_alt;
    n_pri = __reduce_add_sync(0xffffffffu, n_pri);
    int tmp = o.a + o.mat[1] * -1;  // mem_mark_primary_se_core
    tmp = o.o_del + o.e_del > tmp ? o.o_del + o.e_del : tmp;
    tmp = o.o_ins + o.e_ins > tmp ? o.o_ins + o.e_ins : tmp;
    // primary k < 32 in lane k's registers (span and index), the others in zq and z
    int nz = 1, rqb = lane == 0 ? a[0].qb : 0, rqe = lane == 0 ? a[0].qe : 0, rj = 0;
    int sqb = 0, sqe = 0;  // the spans of hits i0 + lane, loaded 32 at a time
    for (int i = 1; i < n; ++i) {
        if ((i - 1) % 32 == 0) {
            int h = i + lane;
            sqb = h < n ? a[h].qb : 0; sqe = h < n ? a[h].qe : 0;
        }
        int qb = __shfl_sync(0xffffffffu, sqb, (i - 1) % 32), qe = __shfl_sync(0xffffffffu, sqe, (i - 1) % 32);
        int found = -1;
        for (int k0 = 0; k0 < nz; k0 += 32) {
            int k = k0 + lane, j = 0;
            bool hit = false;
            if (k < nz) {
                int pqb = rqb, pqe = rqe;
                j = rj;
                if (k0) { int2 q = zq[k]; pqb = q.x; pqe = q.y; j = z[k]; }
                int b_max = pqb > qb ? pqb : qb, e_min = pqe < qe ? pqe : qe;
                if (e_min > b_max) {
                    int li = qe - qb, lj = pqe - pqb, min_l = li < lj ? li : lj;
                    hit = (float)(e_min - b_max) >= (float)min_l * mask_level;
                }
            }
            unsigned m = __ballot_sync(0xffffffffu, hit);
            if (m) { found = __shfl_sync(0xffffffffu, j, __ffs(m) - 1); break; }
        }
        if (found >= 0) {
            if (lane == 0) a[i].secondary = found;
        } else {
            if (nz < 32) {
                if (lane == nz) { rqb = qb; rqe = qe; rj = i; }
            } else if (lane == 0) {
                z[nz] = i; zq[nz] = make_int2(qb, qe);
            }
            ++nz;
        }
        __syncwarp();
    }
    // then sub and sub_n of each primary: the hits are by score down, so the first hit to set sub has the largest
    // score of those that would (scores are positive)
    for (int i = 1 + lane; i < n; i += 32) {
        int j = a[i].secondary;  // presort_primary set it to -1
        if (j >= 0) {
            int sc = a[i].score;
            atomicMax(&a[j].sub, sc);
            if (a[j].score - sc <= tmp && (a[j].is_alt || !a[i].is_alt)) atomicAdd(&a[j].sub_n, 1);
        }
    }
    __syncwarp();
    for (int i = lane; i < n; i += 32) {
        Reg* p = &a[i];
        p->secondary_all = i;
        if (!p->is_alt && p->secondary >= 0 && a[p->secondary].is_alt) p->alt_sc = a[p->secondary].score;
    }
    __syncwarp();
    if (n_pri < n) {  // ALT hits: as bwa, by lane 0
        if (lane == 0) mark_primary_tail(o, mask_level, n, n_pri, a, z);
    } else {
        for (int i = lane; i < n; i += 32) a[i].secondary_all = a[i].secondary;
    }
    __syncwarp();
    return n_pri;
}

__device__ bool warp_bitonic_sort(unsigned long long* key, unsigned short* val, int n);

// The start of mem_mark_primary_se for the listed reads, one warp per read: the fields it resets, the hashes, and
// the sort by mem_ars_hash. The sort runs on 64-bit keys: score down, ALT, then the top 47 bits of the hash, which
// order as mem_ars_hash when they differ (any sort then gives bwa's order). A read with two equal keys keeps its
// order and sorted[r] = 0 (mark_primary_se then sorts it as bwa does). Scratch from tstart[w]: tmp (regions),
// keys and idx. Read r has id id0 + r.
extern "C" __global__ void presort_primary(int m, const int* reads, long long id0, const long long* rstart,
                                           const int* n_reg, Reg* regs, const long long* tstart, Reg* tmp,
                                           unsigned long long* keys, unsigned short* idx, unsigned char* sorted) {
    long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (w >= m) return;  // whole warps
    int r = reads[w], n = n_reg[r];
    Reg* a = regs + rstart[r];
    Reg* b = tmp + tstart[w];
    unsigned long long* key = keys + tstart[w];
    unsigned short* ix = idx + tstart[w];
    long long id = id0 + r;
    bool ok = n <= 65535;
    for (int i = lane; i < n; i += 32) {
        Reg& x = a[i];
        x.sub = x.alt_sc = 0; x.secondary = x.secondary_all = -1;
        unsigned long long h = hash_64((unsigned long long)(id + i));
        x.hash = h;
        ok &= x.score >= 0 && x.score < 0x10000 && (x.is_alt == 0 || x.is_alt == 1);
        key[i] = (unsigned long long)(0xffff - x.score) << 48 | (unsigned long long)x.is_alt << 47 | h >> 17;
        ix[i] = (unsigned short)i;
    }
    ok = __all_sync(0xffffffffu, ok);
    __syncwarp();
    bool tie = !ok || !warp_bitonic_sort(key, ix, n);
    if (!tie) {
        const int W = sizeof(Reg) / 4;  // gather in order, then copy back, a word per lane
        for (long long x = lane; x < (long long)n * W; x += 32) {
            int t = (int)(x / W);
            ((int*)b)[x] = ((const int*)(a + ix[t]))[x - (long long)t * W];
        }
        __syncwarp();
        for (long long x = lane; x < (long long)n * W; x += 32) ((int*)a)[x] = ((const int*)b)[x];
    }
    if (lane == 0) sorted[r] = tie ? 0 : 1;
}

// mem_approx_mapq_se
__device__ int approx_mapq_se(const Opt& o, const OutOpt& oo, const Reg& a) {
    int sub = a.sub ? a.sub : oo.min_seed_len * o.a;
    sub = a.csub > sub ? a.csub : sub;
    if (sub >= a.score) return 0;
    int l = a.qe - a.qb > a.re - a.rb ? a.qe - a.qb : (int)(a.re - a.rb);
    double identity = 1. - (double)(l * o.a - a.score) / (o.a + (-o.mat[1])) / l;
    int mapq;
    if (a.score == 0) {
        mapq = 0;
    } else if (oo.mapQ_coef_len > 0) {
        double tmp = l < oo.mapQ_coef_len ? 1. : oo.mapQ_coef_fac / log((double)l);
        tmp *= identity * identity;
        mapq = (int)(6.02 * (a.score - sub) / o.a * tmp * tmp + .499);
    } else {
        mapq = (int)(30.0 * (1. - (double)sub / a.score) * log((double)a.seedcov) + .499);
        mapq = identity < 0.95 ? (int)(mapq * identity * identity + .499) : mapq;
    }
    if (a.sub_n > 0) mapq -= (int)(4.343 * log((double)(a.sub_n + 1)) + .499);
    if (mapq > 60) mapq = 60;
    if (mapq < 0) mapq = 0;
    mapq = (int)(mapq * (1. - a.frac_rep) + .499);
    return mapq;
}

// One call of mem_reg2aln: a record of a read (kind 0, or 2 when unmapped), or an entry of a record's XA tag
// (kind 1, for record rec). The output of mem_reg2aln goes to the Aln columns.
struct Job {
    long long rb, re;
    int qb, qe, rid, truesc, w, score, sub, alt_sc, is_alt, flag, mapq, read, kind, rec;
};

__device__ __forceinline__ int get_pri_idx(float XA_drop_ratio, const Reg* a, int i) {
    int k = a[i].secondary_all;
    if (k >= 0 && a[i].score >= a[k].score * (double)XA_drop_ratio) return k;
    return -1;
}

__device__ void job_from(Job& j, const Reg& p, int read, int kind, int rec, int flag, int mapq, int sub) {
    j.rb = p.rb; j.re = p.re; j.qb = p.qb; j.qe = p.qe; j.rid = p.rid; j.truesc = p.truesc; j.w = p.w;
    j.score = p.score; j.sub = sub; j.alt_sc = p.alt_sc; j.is_alt = p.is_alt; j.flag = flag; j.mapq = mapq;
    j.read = read; j.kind = kind; j.rec = rec;
}

// mem_reg2sam's choice of records and mem_gen_alt's XA entries for regions a[0, n) of a read (after mark
// primary). Jobs go to jobs[0, ...): records first, then XA entries; returns their count, *n_rec the records.
// rec_of and cnt: room for n ints each.
__device__ int reg2sam_jobs(const Opt& o, const OutOpt& oo, const Reg* a, int n, int read, int extra_flag,
                            Job* jobs, int* n_rec, int* rec_of, int* cnt) {
    int nj = 0, l = 0, mapq0 = 0;
    for (int k = 0; k < n; ++k) {
        const Reg* p = &a[k];
        rec_of[k] = -1;
        if (p->score < oo.T) continue;
        if (p->secondary >= 0 && (p->is_alt || !(oo.flag & MEM_F_ALL))) continue;
        if (p->secondary >= 0 && p->secondary < 0x7fffffff && p->score < a[p->secondary].score * oo.drop_ratio)
            continue;
        int flag = extra_flag | (p->secondary >= 0 ? 0x100 : 0);
        if (l && p->secondary < 0) flag |= (oo.flag & MEM_F_NO_MULTI) ? 0x10000 : 0x800;
        int mapq = p->secondary < 0 ? approx_mapq_se(o, oo, *p) : 0;
        if (!(oo.flag & MEM_F_KEEP_SUPP_MAPQ) && l && !p->is_alt && mapq > mapq0) mapq = mapq0;
        if (l == 0) mapq0 = mapq;
        int sub = p->secondary >= 0 ? -1 : (p->sub > p->csub ? p->sub : p->csub);
        job_from(jobs[nj++], *p, read, 0, l, flag, mapq, sub);
        rec_of[k] = l++;
    }
    *n_rec = l;
    if (l == 0) {  // an unmapped record
        Job& j = jobs[nj++];
        j.rb = j.re = -1; j.qb = j.qe = 0; j.rid = -1; j.truesc = j.w = j.score = j.sub = j.alt_sc = j.is_alt = 0;
        j.flag = extra_flag | 0x4; j.mapq = 0; j.read = read; j.kind = 2; j.rec = 0;
        *n_rec = 1;
        return nj;
    }
    if (oo.flag & MEM_F_ALL) return nj;
    // mem_gen_alt: the hits of each primary region, kept when there are few enough
    int tot = 0;
    for (int i = 0; i < n; ++i) cnt[i] = 0;
    for (int i = 0; i < n; ++i) {
        int r = get_pri_idx(oo.XA_drop_ratio, a, i);
        if (r >= 0) {
            ++cnt[r]; ++tot;
            if (a[i].is_alt) cnt[r] |= 1 << 30;  // has_alt
        }
    }
    if (tot == 0) return nj;
    for (int i = 0; i < n; ++i) {
        int r = get_pri_idx(oo.XA_drop_ratio, a, i);
        if (r < 0 || rec_of[r] < 0) continue;  // only the XA of records are written
        int c = cnt[r] & ((1 << 30) - 1), has_alt = cnt[r] >> 30;
        if (c > oo.max_XA_hits_alt || (!has_alt && c > oo.max_XA_hits)) continue;
        int mapq = a[i].secondary < 0 ? approx_mapq_se(o, oo, a[i]) : 0;
        job_from(jobs[nj++], a[i], read, 1, rec_of[r], 0, mapq, a[i].sub > a[i].csub ? a[i].sub : a[i].csub);
    }
    return nj;
}

__device__ void load_out_opt(OutOpt& oo, const int* ioo, const float* foo, double coef_fac) {
    oo.T = ioo[0]; oo.max_XA_hits = ioo[1]; oo.max_XA_hits_alt = ioo[2]; oo.min_seed_len = ioo[3];
    oo.mapQ_coef_len = ioo[4]; oo.flag = ioo[5];
    oo.drop_ratio = foo[0]; oo.XA_drop_ratio = foo[1]; oo.mask_level = foo[2];
    oo.mapQ_coef_fac = coef_fac;
}

// Single-end reads, one thread per read: mem_mark_primary_se (id = first_id + r), then the jobs of
// mem_reg2sam. Jobs of read r go to jobs[rstart[r] + r, ...) (room for its regions and one more).
extern "C" __global__ void finalize_se(int n_reads, long long first_id, const long long* rstart, const int* n_reg,
                                       Reg* regs, int* scratch, const signed char* mat, const int* iopt,
                                       const int* ioo, const float* foo, double coef_fac, Job* jobs, int* n_jobs,
                                       int* n_rec) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_reads) return;
    Opt o;
    load_opt(o, mat, iopt);
    OutOpt oo;
    load_out_opt(oo, ioo, foo, coef_fac);
    long long s0 = rstart[r];
    int n = n_reg[r];
    Reg* a = regs + s0;
    int* z = scratch + 2 * s0;
    mark_primary_se(o, oo.mask_level, n, a, first_id + r, z);
    int nr;
    n_jobs[r] = reg2sam_jobs(o, oo, a, n, r, 0, jobs + s0 + r, &nr, z, z + n);
    n_rec[r] = nr;
}

// ------------------------------------------------------------------ mem_reg2aln: CIGAR, NM, MD

__device__ __forceinline__ int infer_bw(int l1, int l2, int score, int a, int q, int r) {
    if (l1 == l2 && l1 * a - score < (q + r - a) << 1) return 0;
    int w = (int)((double)((l1 < l2 ? l1 : l2) * a - score - q) / r + 2.);
    int d = l1 - l2 < 0 ? l2 - l1 : l1 - l2;
    if (w < d) w = d;
    return w;
}

// The band of bwa_gen_cigar2 for a w_ asked for
__device__ int gen_cigar_band(const Opt& o, int l_query, int rlen, int w_) {
    int max_ins = (int)((double)(((l_query + 1) >> 1) * o.mat[0] - o.o_ins) / o.e_ins + 1.);
    int max_del = (int)((double)(((l_query + 1) >> 1) * o.mat[0] - o.o_del) / o.e_del + 1.);
    int max_gap = max_ins > max_del ? max_ins : max_del;
    max_gap = max_gap > 1 ? max_gap : 1;
    int d = rlen - l_query;
    d = d < 0 ? -d : d;
    int w = (max_gap + d + 1) >> 1;
    w = w < w_ ? w : w_;
    int min_w = d + 3;
    return w > min_w ? w : min_w;
}

// mem_reg2aln on the GPU, one warp per job. The query and the reference of the job, the DP row and (when it
// fits) the backtrack matrix sit in this warp's shared memory; the lanes cover the band 32 columns at a time.
// In ksw_global2, M depends on the previous row only, E on M and E of the column, and F on M of the row only:
// F(j) = max(MINUS_INF - (j - beg) * e_ins, max over k in [beg, j) of M(k) - oe_ins - (j - 1 - k) * e_ins), a
// max-plus prefix scan. The integer arithmetic is bwa's, -inf sentinels included, so the directions match.
#define ZCAP 8192  // backtrack bytes kept in shared memory per warp
#define GDP_BYTES (MAX_LEN + 16 + PATCH_CAP + 16 + 8 * (MAX_LEN + 2) + ZCAP)

struct GDp { unsigned char *q, *t, *z; int *eh_h, *eh_e; };

__device__ GDp gdp_of(unsigned char* base) {
    GDp g;
    g.q = base; g.t = base + MAX_LEN + 16;
    g.eh_h = (int*)(g.t + PATCH_CAP + 16); g.eh_e = g.eh_h + MAX_LEN + 2;
    g.z = (unsigned char*)(g.eh_e + MAX_LEN + 2);
    return g;
}

// The query (nt4; '-' as N) and reference of a job into shared memory, both reversed on the reverse strand
__device__ void job_seqs_warp(const unsigned char* query, int qb, int l_query, const unsigned char* pac,
                              long long l_pac, long long rb, int rlen, unsigned char* qbuf, unsigned char* rbuf) {
    int lane = threadIdx.x & 31, rev = rb >= l_pac;
    for (int k = lane; k < rlen; k += 32) rbuf[rev ? rlen - 1 - k : k] = (unsigned char)ref_base(pac, l_pac, rb + k);
    for (int k = lane; k < l_query; k += 32) {
        unsigned char c = query[qb + k];
        qbuf[rev ? l_query - 1 - k : k] = c < 5 ? c : 4;
    }
    __syncwarp();
}

// ksw_global2 of q[0, qlen) and t[0, tlen) with band w, for one warp; with z, the backtrack matrix too (n_col
// columns). Returns its score, lane-uniform.
__device__ int ksw_global2_warp(int qlen, const unsigned char* q, int tlen, const unsigned char* t, const Opt& o,
                                int w, int* eh_h, int* eh_e, unsigned char* z, int n_col) {
    const unsigned FULL = 0xffffffffu;
    const int SCAN_NONE = (int)0x80000000;
    int lane = threadIdx.x & 31;
    int oe_del = o.o_del + o.e_del, oe_ins = o.o_ins + o.e_ins;
    for (int j = lane; j <= qlen; j += 32) {
        eh_h[j] = j == 0 ? 0 : j <= w ? -(o.o_ins + o.e_ins * j) : MINUS_INF;
        eh_e[j] = MINUS_INF;
    }
    __syncwarp();
    for (int i = 0; i < tlen; ++i) {
        const signed char* mrow = o.mat + t[i] * 5;
        int beg = i > w ? i - w : 0;
        int end = i + w + 1 < qlen ? i + w + 1 : qlen;
        int prev_h = beg == 0 ? -(o.o_del + o.e_del * (i + 1)) : MINUS_INF;  // h1: H(i, j - 1)
        int carry = SCAN_NONE;
        unsigned char* zi = z ? z + (long long)i * n_col : 0;
        for (int j0 = beg; j0 < end; j0 += 32) {
            int j = j0 + lane;
            bool in = j < end;
            int m = 0, e = 0;
            if (in) { m = eh_h[j] + mrow[q[j]]; e = eh_e[j]; }
            int incl = in ? m - oe_ins + j * o.e_ins : SCAN_NONE;
#pragma unroll
            for (int dd = 1; dd < 32; dd <<= 1) {
                int v = __shfl_up_sync(FULL, incl, dd);
                if (lane >= dd) incl = incl > v ? incl : v;
            }
            int P = __shfl_up_sync(FULL, incl, 1);
            if (lane == 0) P = SCAN_NONE;
            P = P > carry ? P : carry;
            int f = MINUS_INF - (j - beg) * o.e_ins;
            if (P != SCAN_NONE) { int g = P - (j - 1) * o.e_ins; f = f > g ? f : g; }
            unsigned char d = m >= e ? 0 : 1;
            int h = m >= e ? m : e;
            d = h >= f ? d : 2;
            h = h >= f ? h : f;
            int x = m - oe_del;
            int en = e - o.e_del;
            d |= en > x ? 1 << 2 : 0;
            en = en > x ? en : x;
            x = m - oe_ins;
            d |= f - o.e_ins > x ? 2 << 4 : 0;
            int hp = __shfl_up_sync(FULL, h, 1);
            if (lane == 0) hp = prev_h;
            if (in) {
                eh_h[j] = hp;
                eh_e[j] = en;
                if (zi) zi[j - beg] = d;
            }
            int last = end - 1 - j0 < 31 ? end - 1 - j0 : 31;
            prev_h = __shfl_sync(FULL, h, last);
            int cc = __shfl_sync(FULL, incl, last);
            carry = carry > cc ? carry : cc;
        }
        __syncwarp();
        if (lane == 0) { eh_h[end] = prev_h; eh_e[end] = MINUS_INF; }
        __syncwarp();
    }
    return eh_h[qlen];
}

// mem_reg2aln, first pass, one warp per job: the band bwa keeps (w_ of its last bwa_gen_cigar2 call), and the
// bytes of its backtrack matrix when they do not fit in shared memory (else 0)
extern "C" __global__ void reg2aln_band(int n_jobs, const Job* jobs, const unsigned char* seqs, const long long* off,
                                        const unsigned char* pac, long long l_pac, const signed char* mat,
                                        const int* iopt, int* w_final, long long* z_bytes, int* err) {
    extern __shared__ __align__(16) unsigned char gdp_all[];
    long long t = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (t >= n_jobs) return;  // whole warps
    GDp g = gdp_of(gdp_all + (threadIdx.x >> 5) * GDP_BYTES);
    const Job& j = jobs[t];
    if (lane == 0) { w_final[t] = 0; z_bytes[t] = 0; }
    if (j.kind == 2 || j.kind == 4) return;
    Opt o;
    load_opt(o, mat, iopt);
    int qb = j.qb, qe = j.qe, l_query = qe - qb;
    long long rb = j.rb, re = j.re;
    int rlen = (int)(re - rb);
    if (rlen > PATCH_CAP || l_query > MAX_LEN) { if (lane == 0) atomicExch(err, 1); return; }
    int tmp = infer_bw(l_query, rlen, j.truesc, o.a, o.o_del, o.e_del);
    int w2 = infer_bw(l_query, rlen, j.truesc, o.a, o.o_ins, o.e_ins);
    w2 = w2 > tmp ? w2 : tmp;
    if (w2 > o.w) w2 = w2 < j.w ? w2 : j.w;
    job_seqs_warp(seqs + off[j.read], qb, l_query, pac, l_pac, rb, rlen, g.q, g.t);
    int i = 0, last_sc = -(1 << 30), score, used;
    do {
        w2 = w2 < o.w << 2 ? w2 : o.w << 2;
        used = w2;
        if (l_query == rlen && w2 == 0) {
            score = 0;
            for (int k = lane; k < l_query; k += 32) score += o.mat[g.t[k] * 5 + g.q[k]];
            score = __reduce_add_sync(0xffffffffu, score);
        } else {
            score = ksw_global2_warp(l_query, g.q, rlen, g.t, o, gen_cigar_band(o, l_query, rlen, w2), g.eh_h, g.eh_e,
                                     0, 0);
        }
        if (score == last_sc || w2 == o.w << 2) break;
        last_sc = score;
        w2 <<= 1;
    } while (++i < 3 && score < j.truesc - o.a);
    if (lane == 0) {
        w_final[t] = used;
        if (!(l_query == rlen && used == 0)) {
            int w = gen_cigar_band(o, l_query, rlen, used);
            int n_col = l_query < 2 * w + 1 ? l_query : 2 * w + 1;
            long long zb = (long long)n_col * rlen;
            z_bytes[t] = zb > ZCAP ? zb : 0;
        }
    }
}

__device__ __forceinline__ void push_cigar(unsigned* cigar, int* n, int op, int len) {
    if (*n == 0 || op != (int)(cigar[*n - 1] & 0xf)) cigar[(*n)++] = (unsigned)len << 4 | op;
    else cigar[*n - 1] += (unsigned)len << 4;
}

__device__ int put_uint(char* s, int n, unsigned v) {  // decimal digits of v at s + n
    char d[12];
    int k = 0;
    do { d[k++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (k) s[n++] = d[--k];
    return n;
}

// The end of mem_reg2aln after the global alignment, one thread: NM and MD, leading or trailing deletions
// squeezed out, clipping, the contig and position. qbuf and rbuf as job_seqs makes them.
__device__ void reg2aln_tail(int t, const Job& j, const unsigned char* qbuf, const unsigned char* rbuf, int l_seq,
                             long long l_pac, const long long* ctg_off, int n_ctg, unsigned* cigar, int n_cigar,
                             char* md, long long md_cap, int* a_rid, long long* a_pos, int* a_rev, int* a_ncig,
                             int* a_nm, int* a_mdlen) {
    int qb = j.qb, qe = j.qe;
    long long rb = j.rb, re = j.re;
    // NM and MD, on the sequences as aligned (reversed on the reverse strand)
    const char* int2base = rb < l_pac ? "ACGTN" : "TGCAN";
    int x = 0, y = 0, u = 0, n_mm = 0, n_gap = 0, ml = 0;
    for (int k = 0; k < n_cigar; ++k) {
        int op = cigar[k] & 0xf, len = cigar[k] >> 4;
        if (op == 0) {
            for (int i = 0; i < len; ++i) {
                if (qbuf[x + i] != rbuf[y + i]) {
                    if (ml + 12 > md_cap) { a_ncig[t] = -1; return; }  // out of room: redone with more
                    ml = put_uint(md, ml, u);
                    md[ml++] = int2base[rbuf[y + i]];
                    ++n_mm; u = 0;
                } else ++u;
            }
            x += len; y += len;
        } else if (op == 2) {
            if (k > 0 && k < n_cigar - 1) {
                if (ml + 12 + len > md_cap) { a_ncig[t] = -1; return; }
                ml = put_uint(md, ml, u);
                md[ml++] = '^';
                for (int i = 0; i < len; ++i) md[ml++] = int2base[rbuf[y + i]];
                u = 0; n_gap += len;
            }
            y += len;
        } else if (op == 1) { x += len; n_gap += len; }
    }
    if (ml + 11 > md_cap) { a_ncig[t] = -1; return; }
    ml = put_uint(md, ml, u);
    int is_rev;
    long long pos = rb < l_pac ? rb : re - 1;
    is_rev = pos >= l_pac;
    pos = depos(l_pac, pos);
    if (n_cigar > 0) {  // squeeze out leading or trailing deletions
        if ((cigar[0] & 0xf) == 2) {
            pos += cigar[0] >> 4;
            --n_cigar;
            for (int k = 0; k < n_cigar; ++k) cigar[k] = cigar[k + 1];
        } else if ((cigar[n_cigar - 1] & 0xf) == 2) {
            --n_cigar;
        }
    }
    if (qb != 0 || qe != l_seq) {  // add clipping to CIGAR
        int clip5 = is_rev ? l_seq - qe : qb, clip3 = is_rev ? qb : l_seq - qe;
        if (clip5) {
            for (int k = n_cigar; k > 0; --k) cigar[k] = cigar[k - 1];
            cigar[0] = (unsigned)clip5 << 4 | 3;
            ++n_cigar;
        }
        if (clip3) cigar[n_cigar++] = (unsigned)clip3 << 4 | 3;
    }
    int rid = pos2rid(ctg_off, n_ctg, l_pac, pos);
    a_rid[t] = rid; a_pos[t] = pos - ctg_off[rid]; a_rev[t] = is_rev; a_ncig[t] = n_cigar;
    a_nm[t] = n_mm + n_gap; a_mdlen[t] = ml;
}


// mem_reg2aln, second pass, one warp per job: the global alignment with its backtrack, CIGAR (bwa's op codes
// MIDSH), NM and MD, the position. CIGAR and MD of job t: at cig_start[t] and md_start[t]; the backtrack matrix
// in shared memory, or at z_start[t] when the first pass gave it bytes.
extern "C" __global__ void reg2aln_cigar(int n_jobs, const Job* jobs, const unsigned char* seqs,
                                         const long long* off, const int* lens, const unsigned char* pac,
                                         long long l_pac, const long long* ctg_off, int n_ctg,
                                         const signed char* mat, const int* iopt, const int* w_final,
                                         const long long* z_start, unsigned char* z_all,
                                         const long long* cig_start, unsigned* cigars, const long long* md_start,
                                         char* mds, int* a_rid, long long* a_pos, int* a_rev, int* a_ncig,
                                         int* a_nm, int* a_mdlen, const int* tlist) {
    extern __shared__ __align__(16) unsigned char gdp_all[];
    long long t = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (t >= n_jobs) return;  // whole warps
    if (tlist) t = tlist[t];
    GDp g = gdp_of(gdp_all + (threadIdx.x >> 5) * GDP_BYTES);
    const Job& j = jobs[t];
    if (j.kind == 2 || j.kind == 4) {
        if (lane == 0) { a_rid[t] = -1; a_pos[t] = -1; a_rev[t] = 0; a_ncig[t] = 0; a_nm[t] = 0; a_mdlen[t] = 0; }
        return;
    }
    Opt o;
    load_opt(o, mat, iopt);
    int qb = j.qb, qe = j.qe, l_query = qe - qb, l_seq = lens[j.read];
    long long rb = j.rb, re = j.re;
    int rlen = (int)(re - rb);
    job_seqs_warp(seqs + off[j.read], qb, l_query, pac, l_pac, rb, rlen, g.q, g.t);
    unsigned* cigar = cigars + cig_start[t];
    long long cig_cap = cig_start[t + 1] - cig_start[t];  // with the 2 clipping operations
    int n_cigar = 0, w_ = w_final[t], over = 0;
    if (l_query == rlen && w_ == 0) {
        cigar[0] = (unsigned)l_query << 4;
        n_cigar = 1;
    } else {  // ksw_global2 with the backtrack
        int w = gen_cigar_band(o, l_query, rlen, w_);
        int n_col = l_query < 2 * w + 1 ? l_query : 2 * w + 1;
        unsigned char* z = (long long)n_col * rlen > ZCAP ? z_all + z_start[t] : g.z;
        ksw_global2_warp(l_query, g.q, rlen, g.t, o, w, g.eh_h, g.eh_e, z, n_col);
        if (lane == 0) {
            int i = rlen - 1, k = (i + w + 1 < l_query ? i + w + 1 : l_query) - 1, which = 0;
            while (i >= 0 && k >= 0) {
                if (n_cigar + 5 > cig_cap) { over = 1; break; }  // out of room: redone with more
                which = z[(long long)i * n_col + (k - (i > w ? i - w : 0))] >> (which << 1) & 3;
                if (which == 0) { push_cigar(cigar, &n_cigar, 0, 1); --i; --k; }
                else if (which == 1) { push_cigar(cigar, &n_cigar, 2, 1); --i; }
                else { push_cigar(cigar, &n_cigar, 1, 1); --k; }
            }
            if (!over && i >= 0) push_cigar(cigar, &n_cigar, 2, i + 1);
            if (!over && k >= 0) push_cigar(cigar, &n_cigar, 1, k + 1);
            for (i = 0; i < n_cigar >> 1; ++i) {
                unsigned x = cigar[i]; cigar[i] = cigar[n_cigar - 1 - i]; cigar[n_cigar - 1 - i] = x;
            }
        }
    }
    if (lane == 0) {
        if (over) a_ncig[t] = -1;
        else reg2aln_tail((int)t, j, g.q, g.t, l_seq, l_pac, ctg_off, n_ctg, cigar, n_cigar, mds + md_start[t],
                          md_start[t + 1] - md_start[t], a_rid, a_pos, a_rev, a_ncig, a_nm, a_mdlen);
    }
}

// ------------------------------------------------------------------ BAM records (mem_aln2sam)

struct Buf {  // counts bytes when p is null
    unsigned char* p;
    long long n;
    __device__ void c(unsigned char x) { if (p) p[n] = x; ++n; }
    __device__ void u16(unsigned v) { c(v & 0xff); c((v >> 8) & 0xff); }
    __device__ void u32(unsigned v) { c(v & 0xff); c((v >> 8) & 0xff); c((v >> 16) & 0xff); c(v >> 24); }
    __device__ void str(const char* s, int l) { for (int i = 0; i < l; ++i) c((unsigned char)s[i]); }
    __device__ void dec(long long v) {
        if (v < 0) { c('-'); v = -v; }
        char d[20];
        int k = 0;
        do { d[k++] = (char)('0' + v % 10); v /= 10; } while (v);
        while (k) c((unsigned char)d[--k]);
    }
    // an integer tag, with the smallest type, as samtools stores i of a SAM text
    __device__ void itag(char t0, char t1, long long v) {
        c(t0); c(t1);
        if (v >= 0) {
            if (v <= 255) { c('C'); c((unsigned char)v); }
            else if (v <= 65535) { c('S'); u16((unsigned)v); }
            else { c('I'); u32((unsigned)v); }
        } else {
            if (v >= -128) { c('c'); c((unsigned char)(signed char)v); }
            else if (v >= -32768) { c('s'); u16((unsigned)(unsigned short)(short)v); }
            else { c('i'); u32((unsigned)(int)v); }
        }
    }
};

__device__ __forceinline__ int reg2bin(long long beg, long long end) {
    --end;
    if (beg >> 14 == end >> 14) return (int)(((1 << 15) - 1) / 7 + (beg >> 14));
    if (beg >> 17 == end >> 17) return (int)(((1 << 12) - 1) / 7 + (beg >> 17));
    if (beg >> 20 == end >> 20) return (int)(((1 << 9) - 1) / 7 + (beg >> 20));
    if (beg >> 23 == end >> 23) return (int)(((1 << 6) - 1) / 7 + (beg >> 23));
    if (beg >> 26 == end >> 26) return (int)(((1 << 3) - 1) / 7 + (beg >> 26));
    return 0;
}

struct Alns {  // mem_reg2aln of every job, and the contigs
    const Job* jobs;
    const int *rid, *rev, *ncig, *nm, *mdlen;
    const long long *pos, *cig_start, *md_start;
    const unsigned* cigars;
    const char* mds;
    const char* ctg_names;
    const long long* ctg_name_off;
};

__device__ void put_ctg(Buf& b, const Alns& A, int rid) {
    long long o0 = A.ctg_name_off[rid], o1 = A.ctg_name_off[rid + 1];
    for (long long k = o0; k < o1; ++k) b.c((unsigned char)A.ctg_names[k]);
}

__device__ void put_cigar_text(Buf& b, const Alns& A, int t, const char* ops) {
    const unsigned* cg = A.cigars + A.cig_start[t];
    for (int k = 0; k < A.ncig[t]; ++k) { b.dec(cg[k] >> 4); b.c(ops[cg[k] & 0xf]); }
}

__device__ __forceinline__ int seq4(int c) { return c == 0 ? 1 : c == 1 ? 2 : c == 2 ? 4 : c == 3 ? 8 : 15; }

__device__ long long cigar_rlen(const unsigned* cg, int n) {
    long long l = 0;
    for (int k = 0; k < n; ++k) {
        int op = cg[k] & 0xf;
        if (op == 0 || op == 2) l += cg[k] >> 4;
    }
    return l;
}

// The BAM records of one read: records jobs[j0, j0 + n_rec), then XA entries (kind 1) up to j0 + n_jobs.
// tm: the mate's mate-info job for paired reads (h of mem_sam_pe), -1 for single-end reads.
__device__ long long write_read_records(Buf& b, const Alns& A, long long j0, int n_jobs, int n_rec,
                                        const char* name, int l_name, const unsigned char* seq,
                                        const unsigned char* qual, int l_seq, const char* rg, int l_rg,
                                        int opt_flag, long long tm, long long cb_val, int cb_len,
                                        const char* cb_sfx, int l_cb_sfx) {
    long long start = b.n;
    bool paired = tm >= 0;
    for (int which = 0; which < n_rec; ++which) {
        long long t = j0 + which;
        const Job& jb = A.jobs[t];
        int rid = A.rid[t], is_rev = A.rev[t], n_cigar = rid >= 0 ? A.ncig[t] : 0;
        long long pos = A.pos[t];
        int m_rid = -1, m_rev = 0, m_ncig = 0, m_alt = 0, m_mapq = 0;
        long long m_pos = -1;
        if (paired) {
            m_rid = A.rid[tm]; m_rev = A.rev[tm]; m_ncig = m_rid >= 0 ? A.ncig[tm] : 0; m_pos = A.pos[tm];
            m_alt = A.jobs[tm].is_alt; m_mapq = A.jobs[tm].mapq;
        }
        // mem_aln2sam: flags from the alignments, then each takes the other's position when unmapped
        int flag = jb.flag | (paired ? 0x1 : 0) | (rid < 0 ? 0x4 : 0) | (paired && m_rid < 0 ? 0x8 : 0);
        if (paired && rid < 0 && m_rid >= 0) { rid = m_rid; pos = m_pos; is_rev = m_rev; n_cigar = 0; }
        if (paired && m_rid < 0 && rid >= 0) { m_rid = rid; m_pos = pos; m_rev = is_rev; m_ncig = 0; }
        flag |= (is_rev ? 0x10 : 0) | (paired && m_rev ? 0x20 : 0);
        int flag16 = (flag & 0xffff) | (flag & 0x10000 ? 0x100 : 0);
        const unsigned* cg = A.cigars + A.cig_start[t];
        bool hard = which && !(opt_flag & MEM_F_SOFTCLIP) && !jb.is_alt;
        // SEQ and QUAL: none for secondary hits; clipped bases dropped for supplementary ones
        int qb = 0, qe = l_seq;
        if (flag16 & 0x100) qe = 0;
        else if (n_cigar && hard) {
            int c0 = cg[0] & 0xf, c1 = cg[n_cigar - 1] & 0xf;
            int l0 = (c0 == 3 || c0 == 4) ? (int)(cg[0] >> 4) : 0;
            int l1 = (c1 == 3 || c1 == 4) ? (int)(cg[n_cigar - 1] >> 4) : 0;
            if (!is_rev) { qb += l0; qe -= l1; }
            else { qe -= l0; qb += l1; }
        }
        int out_len = qe - qb;
        long long rlen = 0;
        for (int k = 0; k < n_cigar; ++k) {
            int op = cg[k] & 0xf;
            if (op == 0 || op == 2) rlen += cg[k] >> 4;
        }
        long long rec0 = b.n;
        b.u32(0);  // block_size, set at the end
        b.u32((unsigned)(rid >= 0 ? rid : -1));
        b.u32((unsigned)(rid >= 0 ? pos : -1));
        b.c((unsigned char)(l_name + 1));
        b.c((unsigned char)(rid >= 0 ? jb.mapq : 0));
        long long bpos = rid >= 0 ? pos : -1;
        b.u16((unsigned)reg2bin(bpos, (rid >= 0 && n_cigar && !(flag16 & 0x4)) ? bpos + rlen : bpos + 1));
        b.u16((unsigned)n_cigar);
        b.u16((unsigned)flag16);
        b.u32((unsigned)out_len);
        if (paired && m_rid >= 0) {
            long long tlen = 0;
            if (rid == m_rid && m_ncig && n_cigar) {
                long long p0 = pos + (is_rev ? cigar_rlen(cg, n_cigar) - 1 : 0);
                long long p1 = m_pos + (m_rev ? cigar_rlen(A.cigars + A.cig_start[tm], m_ncig) - 1 : 0);
                tlen = -(p0 - p1 + (p0 > p1 ? 1 : p0 < p1 ? -1 : 0));
            }
            b.u32((unsigned)m_rid); b.u32((unsigned)m_pos); b.u32((unsigned)(int)tlen);
        } else {
            b.u32((unsigned)-1); b.u32((unsigned)-1); b.u32(0);
        }
        b.str(name, l_name); b.c(0);
        for (int k = 0; k < n_cigar; ++k) {
            int c = cg[k] & 0xf;
            if (hard && (c == 3 || c == 4)) c = 4;
            b.u32((cg[k] >> 4) << 4 | (c == 3 ? 4 : c == 4 ? 5 : c));
        }
        for (int i = 0; i < out_len; i += 2) {
            int x[2];
            for (int h = 0; h < 2; ++h) {
                int k = i + h;
                if (k >= out_len) { x[h] = 0; continue; }
                int c = is_rev ? seq[qe - 1 - k] : seq[qb + k];
                c = c > 4 ? 4 : c;
                if (is_rev && c < 4) c = 3 - c;
                x[h] = seq4(c);
            }
            b.c((unsigned char)(x[0] << 4 | x[1]));
        }
        for (int k = 0; k < out_len; ++k) b.c((unsigned char)((is_rev ? qual[qe - 1 - k] : qual[qb + k]) - 33));
        // tags
        if (n_cigar) {
            b.itag('N', 'M', A.nm[t]);
            b.c('M'); b.c('D'); b.c('Z'); b.str(A.mds + A.md_start[t], A.mdlen[t]); b.c(0);
        }
        if (paired && m_ncig) {
            b.c('M'); b.c('C'); b.c('Z');
            const unsigned* mc = A.cigars + A.cig_start[tm];
            for (int k = 0; k < m_ncig; ++k) {
                int c = mc[k] & 0xf;
                if (!(opt_flag & MEM_F_SOFTCLIP) && !m_alt && (c == 3 || c == 4)) c = which ? 4 : 3;
                b.dec(mc[k] >> 4); b.c("MIDSH"[c]);
            }
            b.c(0);
        }
        if (paired) b.itag('M', 'Q', m_mapq);
        if (jb.score >= 0) b.itag('A', 'S', jb.score);
        if (jb.sub >= 0) b.itag('X', 'S', jb.sub);
        if (l_rg) { b.c('R'); b.c('G'); b.c('Z'); b.str(rg, l_rg); b.c(0); }
        if (!(flag16 & 0x100)) {
            int i;
            for (i = 0; i < n_rec; ++i)
                if (i != which && !(A.jobs[j0 + i].flag & 0x100)) break;
            if (i < n_rec) {
                b.c('S'); b.c('A'); b.c('Z');
                for (i = 0; i < n_rec; ++i) {
                    long long u = j0 + i;
                    if (i == which || (A.jobs[u].flag & 0x100)) continue;
                    put_ctg(b, A, A.rid[u]); b.c(',');
                    b.dec(A.pos[u] + 1); b.c(',');
                    b.c(A.rev[u] ? '-' : '+'); b.c(',');
                    put_cigar_text(b, A, (int)u, "MIDSH"); b.c(',');
                    b.dec(A.jobs[u].mapq); b.c(',');
                    b.dec(A.nm[u]); b.c(';');
                }
                b.c(0);
            }
        }
        int n_xa = 0;
        for (int k = n_rec; k < n_jobs; ++k)
            if (A.jobs[j0 + k].kind == 1 && A.jobs[j0 + k].rec == which) ++n_xa;
        if (n_xa) {
            b.c('X'); b.c('A'); b.c('Z');
            for (int k = n_rec; k < n_jobs; ++k) {
                long long u = j0 + k;
                if (A.jobs[u].kind != 1 || A.jobs[u].rec != which) continue;
                put_ctg(b, A, A.rid[u]); b.c(',');
                b.c(A.rev[u] ? '-' : '+'); b.dec(A.pos[u] + 1); b.c(',');
                put_cigar_text(b, A, (int)u, "MIDSHN"); b.c(',');
                b.dec(A.nm[u]); b.c(';');
            }
            b.c(0);
        }
        if (cb_val >= 0 && cb_len > 0) {
            static const char ACGT[4] = {'A', 'C', 'G', 'T'};
            b.c('C'); b.c('B'); b.c('Z');
            for (int k = cb_len - 1; k >= 0; --k)
                b.c((unsigned char)ACGT[(cb_val >> (2 * k)) & 3u]);
            if (l_cb_sfx) b.str(cb_sfx, l_cb_sfx);
            b.c(0);
        }
        if (b.p) {  // block_size
            unsigned bs = (unsigned)(b.n - rec0 - 4);
            b.p[rec0] = bs & 0xff; b.p[rec0 + 1] = (bs >> 8) & 0xff; b.p[rec0 + 2] = (bs >> 16) & 0xff;
            b.p[rec0 + 3] = bs >> 24;
        }
    }
    return b.n - start;
}

// BAM records, one thread per read: sizes (out null) or bytes at out + out_off[r]. With paired, read r's
// mate is read r ^ 1 and its mate-info job the last of its jobs.
extern "C" __global__ void bam_records(int paired, int n_reads, const long long* jstart, const int* n_jobs,
                                  const int* n_rec,
                                  const Job* jobs, const int* a_rid, const long long* a_pos, const int* a_rev,
                                  const int* a_ncig, const int* a_nm, const int* a_mdlen, const long long* cig_start,
                                  const unsigned* cigars, const long long* md_start, const char* mds,
                                  const char* ctg_names, const long long* ctg_name_off, const unsigned char* names,
                                  const long long* name_off, const int* name_len, const unsigned char* seqs,
                                  const unsigned char* quals, const long long* off, const int* lens, const char* rg,
                                  int l_rg, int opt_flag, const long long* read_cb, int cb_len, const char* cb_sfx,
                                  int l_cb_sfx, long long* sizes, unsigned char* out,
                                  const long long* out_off) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_reads) return;
    Alns A;
    A.jobs = jobs; A.rid = a_rid; A.pos = a_pos; A.rev = a_rev; A.ncig = a_ncig; A.nm = a_nm; A.mdlen = a_mdlen;
    A.cig_start = cig_start; A.cigars = cigars; A.md_start = md_start; A.mds = mds;
    A.ctg_names = ctg_names; A.ctg_name_off = ctg_name_off;
    Buf b;
    b.p = out ? out + out_off[r] : 0;
    b.n = 0;
    long long tm = paired ? jstart[r ^ 1] + n_jobs[r ^ 1] - 1 : -1;
    long long cb_val = read_cb ? read_cb[paired ? (r >> 1) : r] : -1;
    long long n = write_read_records(b, A, jstart[r], n_jobs[r], n_rec[r], (const char*)names + name_off[r],
                                     name_len[r], seqs + off[r], quals + off[r], lens[r], rg, l_rg, opt_flag, tm,
                                     cb_val, cb_len, cb_sfx, l_cb_sfx);
    if (!out) sizes[r] = n;
}

// ------------------------------------------------------------------ ksw_align2 (mate rescue)
//
// ksw_u8 and ksw_i16 of bwa are striped Smith-Waterman (Farrar) on SSE2: query position j + k * slen
// sits in lane k of segment j. Their lazy-F loop corrects H but not E, so E, and the results, depend
// on the striping. One warp mirrors it: lane k (k < p: 16 lanes for u8, 8 for i16) holds lane k of
// the segments, in this warp's shared memory; the SSE shifts are shuffles, the early exit a vote.

#define KSW_XBYTE 0x10000
#define KSW_XSTOP 0x20000
#define KSW_XSUBO 0x40000
#define KSW_XSTART 0x80000
#define SW_SLEN ((MAX_LEN + 7) / 8)  // segments at most (i16: 8 lanes)

struct KswR { int score, te, qe, score2, te2, tb, qb, rows; };



struct SwBuf {        // this warp's buffers
    int *H0, *H1, *E, *Hmax;  // [segment * 16 + lane], SW_SLEN segments each
    unsigned long long* b;    // the rows above minsc (global), room for b_cap
    int b_cap;
};

// One pass of ksw_u8 (size 1) or ksw_i16 (size 2). The query is q(k) = q[q_step * k] for k < qlen;
// the target row i is t(i) = t[t_step * i] for i < t_rev, else t_base[i] (the start pass of ksw_align2
// reverses only the first te + 1 bases). Returns with lane-uniform values.
__device__ KswR ksw_sw_warp(int size, int qlen, const unsigned char* q, int q_step, int tlen, const unsigned char* t,
                            int t_step, int t_rev, const unsigned char* t_base, const Opt& o, int xtra, SwBuf& sb) {
    const unsigned FULL = 0xffffffffu;
    int lane = threadIdx.x & 31;
    int p = size == 1 ? 16 : 8, slen = (qlen + p - 1) / p;
    bool act = lane < p;
    unsigned actm = (1u << p) - 1;
    int minsc = (xtra & KSW_XSUBO) ? xtra & 0xffff : 0x10000;
    int endsc = (xtra & KSW_XSTOP) ? xtra & 0xffff : 0x10000;
    int oe_del = o.o_del + o.e_del, oe_ins = o.o_ins + o.e_ins, e_del = o.e_del, e_ins = o.e_ins;
    // ksw_qinit: shift = 256 - min(mat) as uint8, max = max(mat)
    int mn = 127, mx_mat = 0;
    for (int a = 0; a < 25; ++a) { mn = o.mat[a] < mn ? o.mat[a] : mn; mx_mat = o.mat[a] > mx_mat ? o.mat[a] : mx_mat; }
    int shift = (256 - (mn & 0xff)) & 0xff;
    int *H0 = sb.H0, *H1 = sb.H1, *E = sb.E, *Hmax = sb.Hmax;
    if (act)
        for (int j = 0; j < slen; ++j) { E[j * 16 + lane] = 0; H0[j * 16 + lane] = 0; Hmax[j * 16 + lane] = 0; }
    __syncwarp();
    KswR r;
    r.score = 0; r.te = r.qe = r.score2 = r.te2 = r.tb = r.qb = -1; r.rows = 0;
    int gmax = 0, te = -1, n_b = 0;
    for (int i = 0; i < tlen; ++i) {
        int tb = i < t_rev ? t[t_step * i] : t_base[i];
        const signed char* mrow = o.mat + tb * 5;
        int h = __shfl_up_sync(FULL, H0[(slen - 1) * 16 + (lane & 15)], 1);
        if (lane == 0) h = 0;
        int f = 0, mx = 0;
        for (int j = 0; j < slen; ++j) {
            int k = j + lane * slen;
            int sc = (act && k < qlen) ? mrow[q[q_step * k]] : 0;
            if (size == 1) {
                int v = h + sc + shift;
                v = v > 255 ? 255 : v;
                h = v - shift > 0 ? v - shift : 0;
            } else {
                int v = h + sc;
                h = v > 32767 ? 32767 : v < -32768 ? -32768 : v;
            }
            int e = act ? E[j * 16 + lane] : 0;
            h = h > e ? h : e;
            h = h > f ? h : f;
            mx = mx > h ? mx : h;
            if (act) H1[j * 16 + lane] = h;
            int a1 = e - e_del, a2 = h - oe_del;
            a1 = a1 > 0 ? a1 : 0; a2 = a2 > 0 ? a2 : 0;
            if (act) E[j * 16 + lane] = a1 > a2 ? a1 : a2;
            a1 = f - e_ins; a2 = h - oe_ins;
            a1 = a1 > 0 ? a1 : 0; a2 = a2 > 0 ? a2 : 0;
            f = a1 > a2 ? a1 : a2;
            h = act ? H0[j * 16 + lane] : 0;
        }
        __syncwarp();
        for (int kk = 0; kk < 16; ++kk) {  // the lazy-F loop
            f = __shfl_up_sync(FULL, f, 1);
            if (lane == 0) f = 0;
            bool done = false;
            for (int j = 0; j < slen; ++j) {
                int hh = act ? H1[j * 16 + lane] : 0;
                hh = hh > f ? hh : f;
                if (act) H1[j * 16 + lane] = hh;
                hh = hh - oe_ins; hh = hh > 0 ? hh : 0;
                f = f - e_ins; f = f > 0 ? f : 0;
                if ((__ballot_sync(FULL, act && f > hh) & actm) == 0) { done = true; break; }
            }
            if (done) break;
        }
        __syncwarp();
        int imax = __reduce_max_sync(FULL, act ? mx : 0);
        if (imax >= minsc) {  // the b array of ksw.c
            if (n_b == 0 || (int)(unsigned)sb.b[n_b - 1] + 1 != i) {
                if (lane == 0 && n_b < sb.b_cap) sb.b[n_b] = (unsigned long long)imax << 32 | (unsigned)i;
                ++n_b;
            } else if ((int)(sb.b[n_b - 1] >> 32) < imax) {
                if (lane == 0) sb.b[n_b - 1] = (unsigned long long)imax << 32 | (unsigned)i;
            }
            __syncwarp();
        }
        if (imax > gmax) {
            gmax = imax; te = i;
            if (act)
                for (int j = 0; j < slen; ++j) Hmax[j * 16 + lane] = H1[j * 16 + lane];
            __syncwarp();
            if ((size == 1 && gmax + shift >= 255) || gmax >= endsc) break;
        }
        int* x = H1; H1 = H0; H0 = x;
    }
    r.score = size == 1 ? (gmax + shift < 255 ? gmax : 255) : gmax;
    r.te = te;
    if (size == 2 || r.score != 255) {
        int best = -1, qe = -1, n = slen * p;
        for (int i = 0; i < n; ++i) {  // Hmax in memory order: segment i / p, lane i % p
            int v = Hmax[(i / p) * 16 + i % p], k = i / p + i % p * slen;
            if (v > best) { best = v; qe = k; }
            else if (v == best && k < qe) qe = k;
        }
        r.qe = qe;
        if (n_b) {
            if (n_b > sb.b_cap) r.score2 = -2;  // out of room: flagged by the caller
            else {
                int w = (r.score + mx_mat - 1) / mx_mat, low = te - w, high = te + w;
                for (int i = 0; i < n_b; ++i) {
                    int e = (int)(unsigned)sb.b[i];
                    if ((e < low || e > high) && (int)(sb.b[i] >> 32) > r.score2) {
                        r.score2 = (int)(sb.b[i] >> 32);
                        r.te2 = e;
                    }
                }
            }
        }
    }
    __syncwarp();
    return r;
}


// ksw_u8 for one warp with the segments in registers (lane k holds lane k of each segment): the same
// steps as ksw_sw_warp with size 1, which keeps them in shared memory and is used for ksw_i16.
#define SW_NSEG_U8 ((MAX_LEN + 15) / 16)

// The score of target base t (0-3) against query code c, from bwa_fill_scmat's matrix: a, -b, -1 for N;
// a query '-' (code 5) reads mat[t * 5 + 5] as ksw_qinit does: -b, or -1 against T; 255 marks padding (0).
__device__ __forceinline__ int sc_tq(int t, int c, int a, int b) {
    if (c < 4) return c == t ? a : -b;
    if (c == 4) return -1;
    if (c == 5) return t < 3 ? -b : -1;
    return 0;
}

__device__ KswR ksw_u8_warp(int qlen, const unsigned char* q, int q_step, int tlen, const unsigned char* t, int t_step,
                            int t_rev, const unsigned char* t_base, const Opt& o, int xtra, SwBuf& sb) {
    const unsigned FULL = 0xffffffffu;
    int lane = threadIdx.x & 31;
    bool act = lane < 16;
    int slen = (qlen + 15) / 16;
    int minsc = (xtra & KSW_XSUBO) ? xtra & 0xffff : 0x10000;
    int endsc = (xtra & KSW_XSTOP) ? xtra & 0xffff : 0x10000;
    int oe_del = o.o_del + o.e_del, oe_ins = o.o_ins + o.e_ins, e_del = o.e_del, e_ins = o.e_ins;
    int a = o.a, b = -o.mat[1];
    int mn = 127, mx_mat = 0;
    for (int k = 0; k < 25; ++k) { mn = o.mat[k] < mn ? o.mat[k] : mn; mx_mat = o.mat[k] > mx_mat ? o.mat[k] : mx_mat; }
    int shift = (256 - (mn & 0xff)) & 0xff;
    int H0[SW_NSEG_U8], H1[SW_NSEG_U8], E[SW_NSEG_U8], Hmax[SW_NSEG_U8];
    unsigned char Q[SW_NSEG_U8];
#pragma unroll
    for (int j = 0; j < SW_NSEG_U8; ++j) {
        int k = j + lane * slen;
        Q[j] = (act && j < slen && k < qlen) ? q[q_step * k] : 255;
        H0[j] = H1[j] = E[j] = Hmax[j] = 0;
    }
    KswR r;
    r.score = 0; r.te = r.qe = r.score2 = r.te2 = r.tb = r.qb = -1; r.rows = 0;
    int gmax = 0, te = -1, n_b = 0, last_v = 0, last_i = -2, n_rows = 0;
    for (int i = 0; i < tlen; ++i) {
        ++n_rows;
        int tb = i < t_rev ? t[t_step * i] : t_base[i];
        int hl = 0;
#pragma unroll
        for (int j = 0; j < SW_NSEG_U8; ++j)
            if (j == slen - 1) hl = H0[j];
        int h = __shfl_up_sync(FULL, hl, 1);
        if (lane == 0) h = 0;
        int f = 0, mx = 0;
#pragma unroll
        for (int j = 0; j < SW_NSEG_U8; ++j) {
            if (j < slen) {
                int v = h + sc_tq(tb, Q[j], a, b) + shift;
                v = v > 255 ? 255 : v;
                h = v - shift > 0 ? v - shift : 0;
                int e = E[j];
                h = h > e ? h : e;
                h = h > f ? h : f;
                mx = mx > h ? mx : h;
                H1[j] = h;
                int a1 = e - e_del, a2 = h - oe_del;
                a1 = a1 > 0 ? a1 : 0; a2 = a2 > 0 ? a2 : 0;
                E[j] = a1 > a2 ? a1 : a2;
                a1 = f - e_ins; a2 = h - oe_ins;
                a1 = a1 > 0 ? a1 : 0; a2 = a2 > 0 ? a2 : 0;
                f = a1 > a2 ? a1 : a2;
                h = H0[j];
            }
        }
        if (!act) mx = 0;
        for (int kk = 0; kk < 16; ++kk) {  // the lazy-F loop
            f = __shfl_up_sync(FULL, f, 1);
            if (lane == 0) f = 0;
            bool done = false;
#pragma unroll
            for (int j = 0; j < SW_NSEG_U8; ++j) {
                if (j < slen && !done) {
                    int hh = H1[j] > f ? H1[j] : f;
                    H1[j] = hh;
                    hh = hh - oe_ins; hh = hh > 0 ? hh : 0;
                    f = f - e_ins; f = f > 0 ? f : 0;
                    if ((__ballot_sync(FULL, act && f > hh) & 0xffffu) == 0) done = true;
                }
            }
            if (done) break;
        }
        int imax = __reduce_max_sync(FULL, mx);
        if (imax >= minsc) {  // the b array of ksw.c; its last entry kept in registers
            if (n_b == 0 || last_i + 1 != i) {
                if (lane == 0 && n_b < sb.b_cap) sb.b[n_b] = (unsigned long long)imax << 32 | (unsigned)i;
                ++n_b; last_v = imax; last_i = i;
            } else if (last_v < imax) {
                if (lane == 0) sb.b[n_b - 1] = (unsigned long long)imax << 32 | (unsigned)i;
                last_v = imax; last_i = i;
            }
        }
        if (imax > gmax) {
            gmax = imax; te = i;
#pragma unroll
            for (int j = 0; j < SW_NSEG_U8; ++j) Hmax[j] = H1[j];
            if (gmax + shift >= 255 || gmax >= endsc) break;
        }
#pragma unroll
        for (int j = 0; j < SW_NSEG_U8; ++j) H0[j] = H1[j];
    }
    r.score = gmax + shift < 255 ? gmax : 255;
    r.te = te;
    r.rows = n_rows;
    if (r.score != 255) {
        // qe: the smallest query position holding the maximum of Hmax (padding included, as in ksw.c)
        int best = -1;
#pragma unroll
        for (int j = 0; j < SW_NSEG_U8; ++j)
            if (act && j < slen) best = best > Hmax[j] ? best : Hmax[j];
        best = __reduce_max_sync(FULL, best);
        int kmin = 1 << 30;
#pragma unroll
        for (int j = 0; j < SW_NSEG_U8; ++j) {
            int k = j + lane * slen;
            if (act && j < slen && Hmax[j] == best && k < kmin) kmin = k;
        }
        r.qe = __reduce_min_sync(FULL, kmin);
        __syncwarp();
        if (n_b) {
            int w = (r.score + mx_mat - 1) / mx_mat, low = te - w, high = te + w;
            int lim = n_b < sb.b_cap ? n_b : sb.b_cap;
            for (int k = 0; k < lim; ++k) {
                int e = (int)(unsigned)sb.b[k];
                if ((e < low || e > high) && (int)(sb.b[k] >> 32) > r.score2) {
                    r.score2 = (int)(sb.b[k] >> 32);
                    r.te2 = e;
                }
            }
        }
    }
    __syncwarp();
    return r;
}

// ksw_align2 with the flags of mem_matesw: the end, then the start from the reversed sequences
__device__ KswR ksw_align2_warp(int qlen, const unsigned char* q, int tlen, const unsigned char* t, const Opt& o,
                                int xtra, SwBuf& sb) {
    int size = (xtra & KSW_XBYTE) ? 1 : 2;
    bool u8 = size == 1 && qlen <= SW_NSEG_U8 * 16;
#ifdef CUBWA_STATS
    long long c0 = clock64();
    struct Done { long long c0; ~Done() { STAT_ADD(4, clock64() - c0); } } done_{c0};
#endif
    STAT_ADD(0, 1); STAT_ADD(7, (qlen + 15) / 16);
    KswR r = u8 ? ksw_u8_warp(qlen, q, 1, tlen, t, 1, 0, t, o, xtra, sb)
                : ksw_sw_warp(size, qlen, q, 1, tlen, t, 1, 0, t, o, xtra, sb);
    STAT_ADD(1, r.rows);
    if ((xtra & KSW_XSTART) == 0 || ((xtra & KSW_XSUBO) && r.score < (xtra & 0xffff))) return r;
    int stop = KSW_XSTOP | r.score;
    KswR rr = u8 ? ksw_u8_warp(r.qe + 1, q + r.qe, -1, tlen, t + r.te, -1, r.te + 1, t, o, stop, sb)
                 : ksw_sw_warp(size, r.qe + 1, q + r.qe, -1, tlen, t + r.te, -1, r.te + 1, t, o, stop, sb);
    STAT_ADD(2, 1); STAT_ADD(3, rr.rows);
    if (r.score == rr.score) { r.tb = r.te - rr.te; r.qb = r.qe - rr.qe; }
    return r;
}

// Unit test of ksw_align2_warp: one warp per job, b buffers of b_cap per warp
extern "C" __global__ void ksw_test(int n, const long long* qoff, const int* qlen, const unsigned char* qs,
                                    const long long* toff, const int* tlen, const unsigned char* ts,
                                    const int* xtra, const signed char* mat, const int* iopt,
                                    unsigned long long* bbuf, int b_cap, int* out) {
    __shared__ int sh[4 * SW_SLEN * 16 * 2];  // two warps per block
    long long gw = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (gw >= n) return;
    Opt o;
    load_opt(o, mat, iopt);
    int w = threadIdx.x >> 5;
    SwBuf sb;
    sb.H0 = sh + w * 4 * SW_SLEN * 16; sb.H1 = sb.H0 + SW_SLEN * 16; sb.E = sb.H1 + SW_SLEN * 16;
    sb.Hmax = sb.E + SW_SLEN * 16; sb.b = bbuf + gw * b_cap; sb.b_cap = b_cap;
    KswR r = ksw_align2_warp(qlen[gw], qs + qoff[gw], tlen[gw], ts + toff[gw], o, xtra[gw], sb);
    if ((threadIdx.x & 31) == 0) {
        int* d = out + gw * 7;
        d[0] = r.score; d[1] = r.te; d[2] = r.qe; d[3] = r.score2; d[4] = r.te2; d[5] = r.tb; d[6] = r.qb;
    }
}

// ------------------------------------------------------------------ paired reads (bwamem_pair.c)

struct Pes { int low, high, failed; double avg, std; };  // mem_pestat_t

#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440  /* 1/sqrt(2), as in glibc's math.h */
#endif

__device__ __forceinline__ int infer_dir(long long l_pac, long long b1, long long b2, long long* dist) {
    int r1 = b1 >= l_pac, r2 = b2 >= l_pac;
    long long p2 = r1 == r2 ? b2 : (l_pac << 1) - 1 - b2;
    *dist = p2 > b1 ? p2 - b1 : b1 - p2;
    return (r1 == r2 ? 0 : 1) ^ (p2 > b1 ? 0 : 3);
}

__device__ int cal_sub(float mask_level, int min_seed_len, int a, const Reg* r, int n) {
    int j;
    for (j = 1; j < n; ++j) {
        int b_max = r[j].qb > r[0].qb ? r[j].qb : r[0].qb;
        int e_min = r[j].qe < r[0].qe ? r[j].qe : r[0].qe;
        if (e_min > b_max) {
            int lj = r[j].qe - r[j].qb, l0 = r[0].qe - r[0].qb;
            int min_l = lj < l0 ? lj : l0;
            if ((float)(e_min - b_max) >= (float)min_l * mask_level) break;
        }
    }
    return j < n ? r[j].score : min_seed_len * a;
}

// The pairs mem_pestat counts: orientation (-1: none) and distance, one thread per pair
extern "C" __global__ void pe_candidates(int n_pairs, const long long* rstart, const int* n_reg, const Reg* regs,
                                         long long l_pac, float mask_level, int min_seed_len, int a, int max_ins,
                                         int* dir, long long* isize) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    dir[p] = -1; isize[p] = 0;
    const Reg* r0 = regs + rstart[2 * p];
    const Reg* r1 = regs + rstart[2 * p + 1];
    int n0 = n_reg[2 * p], n1 = n_reg[2 * p + 1];
    if (n0 == 0 || n1 == 0) return;
    if (cal_sub(mask_level, min_seed_len, a, r0, n0) > 0.8 * r0[0].score) return;
    if (cal_sub(mask_level, min_seed_len, a, r1, n1) > 0.8 * r1[0].score) return;
    if (r0[0].rid != r1[0].rid) return;
    long long is;
    int d = infer_dir(l_pac, r0[0].rb, r1[0].rb, &is);
    if (is && is <= max_ins) { dir[p] = d; isize[p] = is; }
}

struct PeCtx {  // what the per-pair steps need besides the regions
    Opt o;
    OutOpt oo;
    int pen_unpaired, max_matesw, max_chain_gap, flag;
    float mask_level_redun;
    long long l_pac;
    const unsigned char* pac;
    const long long *ctg_off, *ctg_len;
    int n_ctg;
};

#define MEM_F_NOPAIRING 0x4
#define MEM_F_NO_RESCUE 0x20

// mem_matesw for one warp: SW of the mate (ms) around region a; hits go to ma (sorted by score, deduplicated)
__device__ int matesw_warp(const PeCtx& c, const Pes* pes, const Reg& a, int l_ms, const unsigned char* ms, Reg* ma,
                           int* ma_n, int ma_cap, unsigned char* seqbuf, unsigned char* ref, int ref_cap, SwBuf& sb,
                           int* err) {
    int lane = threadIdx.x & 31;
    int rid_keep_v = -1, *rid_keep = &rid_keep_v;  // bwa's rid: kept from one orientation to the next
    long long l_pac = c.l_pac;
    int skip[4], n = 0;
    for (int r = 0; r < 4; ++r) skip[r] = pes[r].failed ? 1 : 0;
    for (int i = 0; i < *ma_n; ++i) {
        long long dist;
        int r = infer_dir(l_pac, a.rb, ma[i].rb, &dist);
        if (dist >= pes[r].low && dist <= pes[r].high) skip[r] = 1;
    }
    if (skip[0] + skip[1] + skip[2] + skip[3] == 4) return 0;
    for (int r = 0; r < 4; ++r) {
        if (skip[r]) continue;
        int is_rev = (r >> 1 != (r & 1)), is_larger = !(r >> 1);
        const unsigned char* seq = ms;
        if (is_rev) {
            for (int i = lane; i < l_ms; i += 32) seqbuf[l_ms - 1 - i] = ms[i] < 4 ? 3 - ms[i] : 4;
            __syncwarp();
            seq = seqbuf;
        }
        long long rb, re;
        if (!is_rev) {
            rb = is_larger ? a.rb + pes[r].low : a.rb - pes[r].high;
            re = (is_larger ? a.rb + pes[r].high : a.rb - pes[r].low) + l_ms;
        } else {
            rb = (is_larger ? a.rb + pes[r].low : a.rb - pes[r].high) - l_ms;
            re = is_larger ? a.rb + pes[r].high : a.rb - pes[r].low;
        }
        if (rb < 0) rb = 0;
        if (re > l_pac << 1) re = l_pac << 1;
        if (rb < re) {  // bns_fetch_seq
            long long mid = (rb + re) >> 1;
            int rid = pos2rid(c.ctg_off, c.n_ctg, l_pac, depos(l_pac, mid));
            long long far_beg = c.ctg_off[rid], far_end = far_beg + c.ctg_len[rid];
            if (mid >= l_pac) {
                long long t = far_beg;
                far_beg = (l_pac << 1) - far_end;
                far_end = (l_pac << 1) - t;
            }
            rb = rb > far_beg ? rb : far_beg;
            re = re < far_end ? re : far_end;
            *rid_keep = rid;
        }
        if (a.rid == *rid_keep && re - rb >= c.oo.min_seed_len) {
            if (re - rb > ref_cap) { atomicExch(err, 2); return n; }
            for (long long k = lane; k < re - rb; k += 32) ref[k] = (unsigned char)ref_base(c.pac, l_pac, rb + k);
            __syncwarp();
            int xtra = KSW_XSUBO | KSW_XSTART | (l_ms * c.o.a < 250 ? KSW_XBYTE : 0) | (c.oo.min_seed_len * c.o.a);
            KswR aln = ksw_align2_warp(l_ms, seq, (int)(re - rb), ref, c.o, xtra, sb);
            if (aln.score >= c.oo.min_seed_len && aln.qb >= 0) {
                Reg b;
                memset(&b, 0, sizeof(Reg));
                b.rid = a.rid; b.is_alt = a.is_alt;
                b.qb = is_rev ? l_ms - (aln.qe + 1) : aln.qb;
                b.qe = is_rev ? l_ms - aln.qb : aln.qe + 1;
                b.rb = is_rev ? (l_pac << 1) - (rb + aln.te + 1) : rb + aln.tb;
                b.re = is_rev ? (l_pac << 1) - (rb + aln.tb) : rb + aln.te + 1;
                b.score = aln.score; b.csub = aln.score2; b.secondary = -1;
                long long rl = b.re - b.rb, ql = b.qe - b.qb;
                b.seedcov = (int)((rl < ql ? rl : ql) >> 1);
                if (*ma_n >= ma_cap) { atomicExch(err, 3); return n; }
                if (lane == 0) {
                    int i, m = *ma_n;
                    for (i = 0; i < m; ++i)
                        if (ma[i].score < b.score) break;
                    for (int k = m; k > i; --k) ma[k] = ma[k - 1];
                    ma[i] = b;
                }
                ++*ma_n;
                __syncwarp();
            }
            ++n;
        }
        if (n) {
            int m = *ma_n;
#ifdef CUBWA_STATS
            long long c1 = clock64();
#endif
            if (lane == 0)
                m = sort_dedup_patch(c.o, c.max_chain_gap, c.mask_level_redun, l_pac, 0, 0, m, ma, 0, 0, 0, 0);
#ifdef CUBWA_STATS
            STAT_ADD(6, clock64() - c1);
#endif
            *ma_n = __shfl_sync(0xffffffffu, m, 0);
            __syncwarp();
        }
    }
    return n;
}

struct Pair64 { unsigned long long x, y; };

__device__ __forceinline__ bool p64_lt(const Pair64& a, const Pair64& b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

// mem_pair; v: room for n_pri[0] + n_pri[1]. The u list of bwa is kept as its top two and a count.
__device__ int mem_pair_dev(const PeCtx& c, const Pes* pes, Reg* const* a, long long id, int* sub, int* n_sub, int* z,
                            const int* n_pri, Pair64* v) {
    long long l_pac = c.l_pac;
    int nv = 0;
    for (int r = 0; r < 2; ++r)
        for (int i = 0; i < n_pri[r]; ++i) {
            const Reg* e = &a[r][i];
            long long x = e->rb < l_pac ? e->rb : (l_pac << 1) - 1 - e->rb;
            v[nv].x = (unsigned long long)e->rid << 32 | (unsigned long long)(x - c.ctg_off[e->rid]);
            unsigned low = (unsigned)i << 2 | (e->rb >= l_pac) << 1 | r;
            v[nv].y = (unsigned long long)e->score << 32 | low;
            ++nv;
        }
    ks_introsort(nv, v, p64_lt);  // keys are distinct: any sort gives bwa's order
    int tmp = c.o.a + (-c.o.mat[1]);
    tmp = tmp > c.o.o_del + c.o.e_del ? tmp : c.o.o_del + c.o.e_del;
    tmp = tmp > c.o.o_ins + c.o.e_ins ? tmp : c.o.o_ins + c.o.e_ins;
    // bwa hashes p->y ^ id << 8 with id an int: truncated, shifted as an int, then sign-extended
    int idi = (int)id;
    unsigned long long idsh = (unsigned long long)(long long)(int)((unsigned)idi << 8);
    Pair64 best, second;
    int n_u = 0;
    for (int pass = 0; pass < 2; ++pass) {
        int y[4] = {-1, -1, -1, -1};
        for (int i = 0; i < nv; ++i) {
            for (int r = 0; r < 2; ++r) {
                int dir = r << 1 | (int)(v[i].y >> 1 & 1), which;
                if (pes[dir].failed) continue;
                which = r << 1 | (int)((v[i].y & 1) ^ 1);
                if (y[which] < 0) continue;
                for (int k = y[which]; k >= 0; --k) {
                    if ((int)(v[k].y & 3) != which) continue;
                    long long dist = (long long)v[i].x - (long long)v[k].x;
                    if (dist > pes[dir].high) break;
                    if (dist < pes[dir].low) continue;
                    double ns = (dist - pes[dir].avg) / pes[dir].std;
                    double pen = .721 * log(2. * erfc(fabs(ns) * M_SQRT1_2)) * c.o.a;  // .721 = 1/log(4)
                    int q = (int)((v[i].y >> 32) + (v[k].y >> 32) + pen + .499);
                    if (q < 0) q = 0;
                    Pair64 u;
                    u.y = (unsigned long long)k << 32 | (unsigned)i;
                    u.x = (unsigned long long)q << 32 | (hash_64(u.y ^ idsh) & 0xffffffffULL);
                    if (pass == 0) {
                        if (n_u == 0 || p64_lt(best, u)) { second = best; best = u; }
                        else if (n_u == 1 || p64_lt(second, u)) second = u;
                        ++n_u;
                    } else if (!(u.x == best.x && u.y == best.y)) {
                        if (*sub - (int)(u.x >> 32) <= tmp) ++*n_sub;
                    }
                }
            }
            y[v[i].y & 3] = i;
        }
        if (pass == 0) {
            if (n_u == 0) { *sub = 0; *n_sub = 0; return 0; }
            *sub = n_u > 1 ? (int)(second.x >> 32) : 0;
            *n_sub = 0;
        }
    }
    int i = (int)(best.y >> 32), k = (int)(best.y << 32 >> 32);
    z[v[i].y & 1] = (int)(v[i].y << 32 >> 34);
    z[v[k].y & 1] = (int)(v[k].y << 32 >> 34);
    return (int)(best.x >> 32);
}

// The top two of a set by p64_lt, with its size (top valid when n >= 1, second when n >= 2)
struct Top2 { Pair64 b, s; int n; };

__device__ __forceinline__ void top2_add(Top2& t, const Pair64& u) {
    if (t.n == 0 || p64_lt(t.b, u)) { t.s = t.b; t.b = u; }
    else if (t.n == 1 || p64_lt(t.s, u)) t.s = u;
    ++t.n;
}

__device__ __forceinline__ Top2 top2_shfl(const Top2& t, int d) {
    Top2 o;
    o.b.x = __shfl_xor_sync(0xffffffffu, t.b.x, d); o.b.y = __shfl_xor_sync(0xffffffffu, t.b.y, d);
    o.s.x = __shfl_xor_sync(0xffffffffu, t.s.x, d); o.s.y = __shfl_xor_sync(0xffffffffu, t.s.y, d);
    o.n = __shfl_xor_sync(0xffffffffu, t.n, d);
    return o;
}

// mem_pair_dev for a warp (all lanes return the same). Every (hit, orientation) scan of bwa's loop is independent
// given the sorted list, and only the top two candidates (distinct keys) and counts are kept, so the lanes split
// the hits. The keys of v hold the hit index, so they are distinct and any sort gives bwa's order. rk: unused.
__device__ int mem_pair_warp(const PeCtx& c, const Pes* pes, Reg* const* a, long long id, int* sub, int* n_sub,
                             int* z, const int* n_pri, Pair64* v, int* rk) {
    int lane = threadIdx.x & 31;
    long long l_pac = c.l_pac;
    int nv = n_pri[0] + n_pri[1];
    auto make = [&](int e) {
        int r = e < n_pri[0] ? 0 : 1, i = r ? e - n_pri[0] : e;
        const Reg* g = &a[r][i];
        long long x = g->rb < l_pac ? g->rb : (l_pac << 1) - 1 - g->rb;
        Pair64 o;
        o.x = (unsigned long long)g->rid << 32 | (unsigned long long)(x - c.ctg_off[g->rid]);
        unsigned low = (unsigned)i << 2 | (g->rb >= l_pac) << 1 | r;
        o.y = (unsigned long long)g->score << 32 | low;
        return o;
    };
    __syncwarp();
    for (int e = lane; e < nv; e += 32) v[e] = make(e);
    __syncwarp();
    {  // sorted by p64_lt with a bitonic network (ascending comparators only; past nv counts as the largest)
        int N = 1;
        while (N < nv) N <<= 1;
        for (int k = 2; k <= N; k <<= 1)
            for (int j = k >> 1; j > 0; j >>= 1) {
                bool mirror = j == k >> 1;
                for (int cc = lane; cc < N >> 1; cc += 32) {
                    int i0 = ((cc & ~(j - 1)) << 1) | (cc & (j - 1)), i1 = mirror ? i0 ^ (k - 1) : i0 + j;
                    if (i1 < nv) {
                        Pair64 x0 = v[i0], x1 = v[i1];
                        if (p64_lt(x1, x0)) { v[i0] = x1; v[i1] = x0; }
                    }
                }
                __syncwarp();
            }
    }
    int tmp = c.o.a + (-c.o.mat[1]);
    tmp = tmp > c.o.o_del + c.o.e_del ? tmp : c.o.o_del + c.o.e_del;
    tmp = tmp > c.o.o_ins + c.o.e_ins ? tmp : c.o.o_ins + c.o.e_ins;
    int idi = (int)id;
    unsigned long long idsh = (unsigned long long)(long long)(int)((unsigned)idi << 8);
    Top2 t;
    t.n = 0;
    t.b.x = t.b.y = t.s.x = t.s.y = 0;
    int cnt = 0, s = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = lane; i < nv; i += 32) {
            for (int r = 0; r < 2; ++r) {
                int dir = r << 1 | (int)(v[i].y >> 1 & 1);
                if (pes[dir].failed) continue;
                int which = r << 1 | (int)((v[i].y & 1) ^ 1);
                // bwa scans from the last hit of class which before i; past a hit too far away (any class) all
                // are too far
                for (int k = i - 1; k >= 0; --k) {
                    long long dist = (long long)v[i].x - (long long)v[k].x;
                    if (dist > pes[dir].high) break;
                    if ((int)(v[k].y & 3) != which || dist < pes[dir].low) continue;
                    double ns = (dist - pes[dir].avg) / pes[dir].std;
                    double pen = .721 * log(2. * erfc(fabs(ns) * M_SQRT1_2)) * c.o.a;
                    int q = (int)((v[i].y >> 32) + (v[k].y >> 32) + pen + .499);
                    if (q < 0) q = 0;
                    Pair64 u;
                    u.y = (unsigned long long)k << 32 | (unsigned)i;
                    u.x = (unsigned long long)q << 32 | (hash_64(u.y ^ idsh) & 0xffffffffULL);
                    if (pass == 0) top2_add(t, u);
                    else if (!(u.x == t.b.x && u.y == t.b.y) && s - q <= tmp) ++cnt;
                }
            }
        }
        if (pass == 0) {
            for (int d = 16; d; d >>= 1) {  // merge the lanes' top two
                Top2 o = top2_shfl(t, d);
                if (o.n >= 1) top2_add(t, o.b);
                if (o.n >= 2) top2_add(t, o.s);
                t.n += o.n - (o.n >= 1) - (o.n >= 2);
            }
            if (t.n == 0) { *sub = 0; *n_sub = 0; return 0; }
            s = t.n > 1 ? (int)(t.s.x >> 32) : 0;
        }
    }
    *sub = s;
    *n_sub = __reduce_add_sync(0xffffffffu, cnt);
    int i = (int)(t.b.y >> 32), k = (int)(t.b.y << 32 >> 32);
    z[v[i].y & 1] = (int)(v[i].y << 32 >> 34);
    z[v[k].y & 1] = (int)(v[k].y << 32 >> 34);
    __syncwarp();
    return (int)(t.b.x >> 32);
}

__device__ __forceinline__ int raw_mapq(int diff, int a) { return (int)(6.02 * diff / a + .499); }

// The mate-info job of read r (h of mem_sam_pe): mapped from region p, or unmapped (p null)
__device__ void mate_job(Job& j, const Reg* p, int read, int mapq, int flag) {
    if (p) {
        job_from(j, *p, read, 3, 0, flag | (p->secondary >= 0 ? 0x100 : 0), mapq, p->sub > p->csub ? p->sub : p->csub);
    } else {
        j.rb = j.re = -1; j.qb = j.qe = 0; j.rid = -1; j.truesc = j.w = j.score = j.sub = j.alt_sc = j.is_alt = 0;
        j.flag = flag | 0x4; j.mapq = 0; j.read = read; j.kind = 4; j.rec = 0;
    }
}

// mem_sam_pe, part 1: mate rescue, one warp per pair (warps loop over pairs, each with its scratch).
// Regions of read r: regs[rstart[r] + ...], with room for reg_cap[r]; n_reg is updated.
extern "C" __global__ void pe_rescue(int n_pairs, const unsigned char* seqs, const long long* off, const int* lens,
                                     const long long* rstart, int* n_reg, const int* reg_cap, Reg* regs,
                                     const Pes* pes_all, const int* pair_batch, const unsigned char* pac,
                                     long long l_pac, const long long* ctg_off, const long long* ctg_len, int n_ctg,
                                     const signed char* mat, const int* iopt, const int* ioo, const float* foo,
                                     double coef_fac, const int* ipe, float mask_level_redun,
                                     unsigned char* wscratch, long long wscratch_bytes, int ref_cap, int* err,
                                     const int* plist) {
    __shared__ int sh[4 * SW_SLEN * 16 * 2];  // two warps per block (ksw_i16)
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    long long gw = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    long long n_warps = ((long long)gridDim.x * blockDim.x) >> 5;
    PeCtx c;
    load_opt(c.o, mat, iopt);
    load_out_opt(c.oo, ioo, foo, coef_fac);
    c.pen_unpaired = ipe[0]; c.max_matesw = ipe[1]; c.max_chain_gap = ipe[2]; c.flag = ipe[3];
    c.mask_level_redun = mask_level_redun;
    c.l_pac = l_pac; c.pac = pac; c.ctg_off = ctg_off; c.ctg_len = ctg_len; c.n_ctg = n_ctg;
    if (c.flag & MEM_F_NO_RESCUE) return;
    SwBuf sb;
    sb.H0 = sh + w * 4 * SW_SLEN * 16; sb.H1 = sb.H0 + SW_SLEN * 16; sb.E = sb.H1 + SW_SLEN * 16;
    sb.Hmax = sb.E + SW_SLEN * 16;
    unsigned char* ws = wscratch + gw * wscratch_bytes;
    sb.b = (unsigned long long*)ws; sb.b_cap = ref_cap;
    unsigned char* ref = ws + 8LL * ref_cap;
    unsigned char* seqbuf = ref + ref_cap + 16;
    Reg* bcopy = (Reg*)(seqbuf + ((MAX_LEN + 16 + 15) / 16) * 16);
#ifdef CUBWA_STATS
    long long c_start = clock64();
#endif
    for (long long pi = gw; pi < n_pairs; pi += n_warps) {
        long long p = plist ? plist[pi] : pi;
        long long rd[2] = {2 * p, 2 * p + 1};
        Reg* a[2] = {regs + rstart[rd[0]], regs + rstart[rd[1]]};
        int na[2] = {n_reg[rd[0]], n_reg[rd[1]]};
        const Pes* pes = pes_all + 4 * pair_batch[p];
        int nb[2] = {0, 0};
        Reg* bl[2] = {bcopy, bcopy + na[0]};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < na[i]; ++j)
                if (a[i][j].score >= a[i][0].score - c.pen_unpaired) {
                    if (lane == 0) bl[i][nb[i]] = a[i][j];
                    ++nb[i];
                }
        __syncwarp();
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < nb[i] && j < c.max_matesw; ++j)
                matesw_warp(c, pes, bl[i][j], lens[rd[!i]], seqs + off[rd[!i]], a[!i], &na[!i], reg_cap[rd[!i]],
                            seqbuf, ref, ref_cap, sb, err);
        __syncwarp();
        if (lane == 0) { n_reg[rd[0]] = na[0]; n_reg[rd[1]] = na[1]; }
        __syncwarp();
    }
#ifdef CUBWA_STATS
    STAT_ADD(5, clock64() - c_start);
#endif
}

// ---- mate rescue in three steps: the SW jobs of every pair (rescue_plan), the SW (module _sw, or sw_jobs_warp),
// then mem_matesw replayed on their results (pe_rescue_warp). A pair whose replay needs a job the plan left out
// is flagged, and pe_rescue redoes it.

struct SwJob { long long rb, re; int read, pair, key, pad; };  // key: i << 20 | j << 2 | orientation
struct SwOut { int score, te, qe, score2, te2, tb, qb, status; };

// The window of mem_matesw for region a and orientation r: rb, re, and bwa's rid (kept across orientations)
__device__ __forceinline__ void matesw_window(const PeCtx& c, const Pes* pes, const Reg& a, int l_ms, int r,
                                              long long* rb_, long long* re_, int* rid_keep) {
    long long l_pac = c.l_pac;
    int is_rev = (r >> 1 != (r & 1)), is_larger = !(r >> 1);
    long long rb, re;
    if (!is_rev) {
        rb = is_larger ? a.rb + pes[r].low : a.rb - pes[r].high;
        re = (is_larger ? a.rb + pes[r].high : a.rb - pes[r].low) + l_ms;
    } else {
        rb = (is_larger ? a.rb + pes[r].low : a.rb - pes[r].high) - l_ms;
        re = is_larger ? a.rb + pes[r].high : a.rb - pes[r].low;
    }
    if (rb < 0) rb = 0;
    if (re > l_pac << 1) re = l_pac << 1;
    if (rb < re) {  // bns_fetch_seq
        long long mid = (rb + re) >> 1;
        int rid = pos2rid(c.ctg_off, c.n_ctg, l_pac, depos(l_pac, mid));
        long long far_beg = c.ctg_off[rid], far_end = far_beg + c.ctg_len[rid];
        if (mid >= l_pac) {
            long long t = far_beg;
            far_beg = (l_pac << 1) - far_end;
            far_end = (l_pac << 1) - t;
        }
        rb = rb > far_beg ? rb : far_beg;
        re = re < far_end ? re : far_end;
        *rid_keep = rid;
    }
    *rb_ = rb; *re_ = re;
}

// skip[] of mem_matesw: orientations that failed, or where the mate already has a hit in range
// WARP: the lanes of a warp split the mate's hits (all return the same)
template <bool WARP = false>
__device__ __forceinline__ int matesw_skip(const PeCtx& c, const Pes* pes, const Reg& a, const Reg* ma, int ma_n,
                                           int* skip) {
    unsigned sk = 0;
    for (int r = 0; r < 4; ++r) sk |= (pes[r].failed ? 1u : 0u) << r;
    for (int i = WARP ? (threadIdx.x & 31) : 0; i < ma_n; i += WARP ? 32 : 1) {
        long long dist;
        int r = infer_dir(c.l_pac, a.rb, ma[i].rb, &dist);
        if (dist >= pes[r].low && dist <= pes[r].high) sk |= 1u << r;
    }
    if (WARP) sk = __reduce_or_sync(0xffffffffu, sk);
    for (int r = 0; r < 4; ++r) skip[r] = sk >> r & 1;
    return sk == 15;
}

__device__ void pe_ctx(PeCtx& c, const signed char* mat, const int* iopt, const int* ioo, const float* foo,
                       double coef_fac, const int* ipe, float mask_level_redun, const unsigned char* pac,
                       long long l_pac, const long long* ctg_off, const long long* ctg_len, int n_ctg) {
    load_opt(c.o, mat, iopt);
    load_out_opt(c.oo, ioo, foo, coef_fac);
    c.pen_unpaired = ipe[0]; c.max_matesw = ipe[1]; c.max_chain_gap = ipe[2]; c.flag = ipe[3];
    c.mask_level_redun = mask_level_redun;
    c.l_pac = l_pac; c.pac = pac; c.ctg_off = ctg_off; c.ctg_len = ctg_len; c.n_ctg = n_ctg;
}

// The SW jobs mem_matesw may run for pair p: with jobs null, their count (n_jobs[p]); else written at jstart[p].
// Orientations are skipped against the mate's hits before rescue. WARP: all lanes run it, splitting that test.
template <bool WARP>
__device__ void rescue_plan_one(long long p, const long long* rstart, const int* n_reg, const Reg* regs,
                                const int* lens, const Pes* pes_all, const int* pair_batch, const PeCtx& c,
                                int* n_jobs, int* n_into, const long long* jstart, SwJob* jobs) {
    int n = 0, into[2] = {0, 0};  // jobs rescuing read 2p + i
    if (!(c.flag & MEM_F_NO_RESCUE)) {
        const Pes* pes = pes_all + 4 * pair_batch[p];
        for (int i = 0; i < 2; ++i) {
            long long rd = 2 * p + i, rm = 2 * p + !i;
            const Reg* a = regs + rstart[rd];
            const Reg* ma = regs + rstart[rm];
            int na = n_reg[rd], nma = n_reg[rm], l_ms = lens[rm], nb = 0;
            for (int k = 0; k < na && nb < c.max_matesw; ++k) {
                if (a[k].score < a[0].score - c.pen_unpaired) continue;
                int skip[4];
                if (!matesw_skip<WARP>(c, pes, a[k], ma, nma, skip)) {
                    int rid_keep = -1;
                    for (int r = 0; r < 4; ++r) {
                        if (skip[r]) continue;
                        long long rb, re;
                        matesw_window(c, pes, a[k], l_ms, r, &rb, &re, &rid_keep);
                        if (a[k].rid == rid_keep && re - rb >= c.oo.min_seed_len) {
                            if (jobs && (!WARP || (threadIdx.x & 31) == 0)) {
                                SwJob& j = jobs[jstart[p] + n];
                                j.rb = rb; j.re = re; j.read = (int)rm; j.pair = (int)p;
                                j.key = i << 20 | nb << 2 | r; j.pad = 0;
                            }
                            ++n; ++into[!i];
                        }
                    }
                }
                ++nb;
            }
        }
    }
    if (!jobs && (!WARP || (threadIdx.x & 31) == 0)) {
        n_jobs[p] = n; n_into[2 * p] = into[0]; n_into[2 * p + 1] = into[1];
    }
}

// rescue_plan_one for the pairs plist[t], one thread each, or (warp) one warp each
extern "C" __global__ void rescue_plan(int n_list, const int* plist, int warp, const long long* rstart,
                                       const int* n_reg, const Reg* regs, const int* lens, const Pes* pes_all,
                                       const int* pair_batch, long long l_pac, const long long* ctg_off,
                                       const long long* ctg_len, int n_ctg, const signed char* mat, const int* iopt,
                                       const int* ioo, const float* foo, double coef_fac, const int* ipe,
                                       int* n_jobs, int* n_into, const long long* jstart, SwJob* jobs) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (warp) t >>= 5;
    if (t >= n_list) return;
    PeCtx c;
    pe_ctx(c, mat, iopt, ioo, foo, coef_fac, ipe, 0.f, 0, l_pac, ctg_off, ctg_len, n_ctg);
    if (warp)
        rescue_plan_one<true>(plist[t], rstart, n_reg, regs, lens, pes_all, pair_batch, c, n_jobs, n_into, jstart,
                              jobs);
    else
        rescue_plan_one<false>(plist[t], rstart, n_reg, regs, lens, pes_all, pair_batch, c, n_jobs, n_into, jstart,
                               jobs);
}

// ksw_align2 of the listed jobs with the warp code (16-bit scores, or rows the thread code could not keep):
// one warp per job, with per-warp scratch as pe_rescue.
extern "C" __global__ void sw_jobs_warp(int n_list, const int* list, const SwJob* jobs, const unsigned char* seqs,
                                        const long long* off, const int* lens, const unsigned char* pac,
                                        long long l_pac, const signed char* mat, const int* iopt, int min_seed_len,
                                        unsigned char* wscratch, long long wscratch_bytes, int ref_cap, SwOut* out,
                                        int* err) {
    __shared__ int sh[4 * SW_SLEN * 16 * 2];  // two warps per block
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    long long gw = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    long long n_warps = ((long long)gridDim.x * blockDim.x) >> 5;
    Opt o;
    load_opt(o, mat, iopt);
    SwBuf sb;
    sb.H0 = sh + w * 4 * SW_SLEN * 16; sb.H1 = sb.H0 + SW_SLEN * 16; sb.E = sb.H1 + SW_SLEN * 16;
    sb.Hmax = sb.E + SW_SLEN * 16;
    unsigned char* ws = wscratch + gw * wscratch_bytes;
    sb.b = (unsigned long long*)ws; sb.b_cap = ref_cap;
    unsigned char* ref = ws + 8LL * ref_cap;
    unsigned char* seqbuf = ref + ref_cap + 16;
    for (long long li = gw; li < n_list; li += n_warps) {
        int t = list[li];
        SwJob jb = jobs[t];
        int r = jb.key & 3, is_rev = (r >> 1 != (r & 1));
        int l_ms = lens[jb.read];
        const unsigned char* ms = seqs + off[jb.read];
        const unsigned char* seq = ms;
        if (is_rev) {
            for (int i = lane; i < l_ms; i += 32) seqbuf[l_ms - 1 - i] = ms[i] < 4 ? 3 - ms[i] : 4;
            seq = seqbuf;
        }
        long long tlen = jb.re - jb.rb;
        if (tlen > ref_cap) { atomicExch(err, 2); continue; }
        for (long long k = lane; k < tlen; k += 32) ref[k] = (unsigned char)ref_base(pac, l_pac, jb.rb + k);
        __syncwarp();
        int xtra = KSW_XSUBO | KSW_XSTART | (l_ms * o.a < 250 ? KSW_XBYTE : 0) | (min_seed_len * o.a);
        KswR a = ksw_align2_warp(l_ms, seq, (int)tlen, ref, o, xtra, sb);
        if (a.score2 == -2) atomicExch(err, 4);
        if (lane == 0) {
            SwOut v;
            v.score = a.score; v.te = a.te; v.qe = a.qe; v.score2 = a.score2; v.te2 = a.te2; v.tb = a.tb;
            v.qb = a.qb; v.status = 0;
            out[t] = v;
        }
        __syncwarp();
    }
}

// mem_matesw replayed on the SW results, one warp per pair. The list of the mate being rescued lives in shared
// memory: an append-only store of its regions (the structs stay in global memory, new hits appended), the fields
// rescue reads, and the list as store indices: order (bwa's array) and rorder (by end, kept once deduplicated).
//
// mem_sort_dedup_patch (without patching, as in mem_matesw) is replayed in two ways:
// - in full: bwa's introsort on keys and indices (the same comparisons, so the same order as sorting the structs),
//   then its redundancy loop, warp-parallel over the earlier hits of each hit;
// - incrementally, when one hit b joins a list this function has already deduplicated (pairwise non-redundant,
//   no duplicates, sorted) and no two regions end at the same position: only pairs with b can be redundant, and
//   every order is unique, so the result is b's own scan back and the scans that reach b, without sorting.
// A dedup of an unchanged deduplicated list changes nothing but n_comp.
#define RANK_SORT_MAX 65535  // longer lists sort with ks_introsort

struct RescueList {  // qb, qe and score in 16 bits: read lengths stay below 2^15 (see len_bucket)
    long long *rb, *re;
    unsigned long long* key;
    int* rid;
    short *qb, *qe, *score;
    unsigned short *order, *rorder;
    unsigned char* nc1;  // n_comp set to 1 by a dedup
};

__device__ RescueList rescue_list(unsigned char* sm, int s_cap) {
    RescueList L;
    L.rb = (long long*)sm; L.re = L.rb + s_cap; L.key = (unsigned long long*)(L.re + s_cap);
    L.rid = (int*)(L.key + s_cap);
    L.qb = (short*)(L.rid + s_cap); L.qe = L.qb + s_cap; L.score = L.qe + s_cap;
    L.order = (unsigned short*)(L.score + s_cap); L.rorder = L.order + s_cap;
    L.nc1 = (unsigned char*)(L.rorder + s_cap);
    return L;
}

__device__ __forceinline__ void rescue_put(RescueList& L, int k, const Reg& r) {
    L.rb[k] = r.rb; L.re[k] = r.re; L.qb[k] = r.qb; L.qe[k] = r.qe; L.score[k] = r.score; L.rid[k] = r.rid;
    L.nc1[k] = 0;
}

// the test of mem_sort_dedup_patch: q before p by end, one of them redundant
__device__ __forceinline__ bool rescue_redundant(const RescueList& L, int q, int p, float mlr) {
    long long orr = L.re[q] - L.rb[p];
    long long oq = L.qb[q] < L.qb[p] ? L.qe[q] - L.qb[p] : L.qe[p] - L.qb[q];
    long long mr = L.re[q] - L.rb[q] < L.re[p] - L.rb[p] ? L.re[q] - L.rb[q] : L.re[p] - L.rb[p];
    long long mq = L.qe[q] - L.qb[q] < L.qe[p] - L.qb[p] ? L.qe[q] - L.qb[q] : L.qe[p] - L.qb[p];
    return orr > mlr * mr && oq > mlr * mq;
}

__device__ __forceinline__ bool rescue_ars_lt(const RescueList& L, int x, int y) {  // mem_ars
    return L.score[x] > L.score[y] ||
           (L.score[x] == L.score[y] && (L.rb[x] < L.rb[y] || (L.rb[x] == L.rb[y] && L.qb[x] < L.qb[y])));
}

__device__ __forceinline__ bool rescue_alive(const RescueList& L, int x) { return L.qe[x] > L.qb[x]; }

// in-place: keep src[t] (t < n) for which keep holds, in order; returns how many
template <typename Keep>
__device__ int warp_compact(unsigned short* a, int n, Keep keep) {
    int lane = threadIdx.x & 31, m = 0;
    for (int t0 = 0; t0 < n; t0 += 32) {
        int t = t0 + lane;
        unsigned short x = t < n ? a[t] : 0;
        bool k = t < n && keep(x);
        unsigned bal = __ballot_sync(0xffffffffu, k);
        __syncwarp();
        if (k) a[m + __popc(bal & ((1u << lane) - 1))] = x;
        m += __popc(bal);
        __syncwarp();
    }
    return m;
}

// insert x at position pos of a[0, n)
__device__ void warp_insert(unsigned short* a, int n, int pos, unsigned short x) {
    int lane = threadIdx.x & 31;
    for (int t1 = n; t1 > pos; t1 -= 32) {  // shift a[pos, n) right, from the end
        int t = t1 - 1 - lane;
        unsigned short v = t >= pos ? a[t] : 0;
        __syncwarp();
        if (t >= pos) a[t + 1] = v;
        __syncwarp();
    }
    if (lane == 0) a[pos] = x;
    __syncwarp();
}

// flag: some two regions of rorder end at the same position
__device__ bool rescue_end_ties(const RescueList& L, int n) {
    int lane = threadIdx.x & 31;
    bool tie = false;
    for (int t = lane + 1; t < n; t += 32) tie |= L.re[L.rorder[t]] == L.re[L.rorder[t - 1]];
    return __any_sync(0xffffffffu, tie);
}

// key[0, n) and val[0, n) sorted together by key, in place, by a bitonic network with ascending comparators only
// (an element past n counts as the largest key, so its comparators are skipped). Returns false when two keys are
// equal.
__device__ bool warp_bitonic_sort(unsigned long long* key, unsigned short* val, int n) {
    int lane = threadIdx.x & 31;
    int N = 1;
    while (N < n) N <<= 1;
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            bool mirror = j == k >> 1;  // the first step of a merge compares mirrored halves
            for (int c = lane; c < N >> 1; c += 32) {
                int i = ((c & ~(j - 1)) << 1) | (c & (j - 1));  // (c / j) * 2j + c % j, j a power of 2
                int p = mirror ? i ^ (k - 1) : i + j;
                if (p < n) {
                    unsigned long long a = key[i], b = key[p];
                    if (a > b) {
                        key[i] = b; key[p] = a;
                        unsigned short v = val[i]; val[i] = val[p]; val[p] = v;
                    }
                }
            }
            __syncwarp();
        }
    }
    bool tie = false;
    for (int t = lane; t + 1 < n; t += 32) tie |= key[t] == key[t + 1];
    return !__any_sync(0xffffffffu, tie);
}

// ks_combsort of a[s, s + m) (m >= 2) with lt(x, y) = (x >> 16) < (y >> 16), by a warp, to the same arrangement.
// A pass at gap g > 2 runs once: on each chain of the elements g apart it is one bubble pass, whose carried element
// is the last one with the largest key so far, a segmented scan. The passes at gap 2 run until nothing moves: each
// of the two chains ends up sorted stably; the insertion sort after them sorts stably. scratch: m entries.
__device__ void warp_combsort_hi48(unsigned long long* a, int s, int m, unsigned short* scratch) {
    int lane = threadIdx.x & 31;
    auto K = [](unsigned long long x) { return x >> 16; };
    const double shrink_factor = 1.2473309501039786540366528676643;
    long long gap = m;
    while (gap > 2) {
        gap = (long long)(gap / shrink_factor);
        if (gap == 9 || gap == 10) gap = 11;
        if (gap <= 2) break;
        int g = (int)gap, q = m / g, r = m % g;
        unsigned long long cv = 0, ce = 0;  // the scan carried from the last lane of the previous chunk
        int cc = -1;
        for (int f0 = 0; f0 < m; f0 += 32) {
            int f = f0 + lane, c, p, len;
            if (f < r * (q + 1)) { c = f / (q + 1); p = f % (q + 1); len = q + 1; }
            else { int f1 = f - r * (q + 1); c = r + f1 / q; p = f1 % q; len = q; }
            bool valid = f < m;
            int idx = s + c + p * g;
            unsigned long long e = valid ? a[idx] : 0;
            unsigned long long v = K(e) << 16 | (unsigned)p, ev = e;
            for (int d = 1; d < 32; d <<= 1) {  // inclusive max scan within the chain
                unsigned long long v2 = __shfl_up_sync(0xffffffffu, v, d), e2 = __shfl_up_sync(0xffffffffu, ev, d);
                int c2 = __shfl_up_sync(0xffffffffu, c, d);
                if (lane >= d && c2 == c && v2 > v) { v = v2; ev = e2; }
            }
            if (cc == c && cv > v) { v = cv; ev = ce; }
            unsigned long long pe = __shfl_up_sync(0xffffffffu, ev, 1);  // carried at p - 1
            if (lane == 0) pe = ce;
            __syncwarp();
            if (valid && p >= 1) a[idx - g] = K(e) < K(pe) ? e : pe;
            if (valid && p == len - 1) a[idx] = ev;
            __syncwarp();
            cv = __shfl_sync(0xffffffffu, v, 31); ce = __shfl_sync(0xffffffffu, ev, 31);
            cc = __shfl_sync(0xffffffffu, c, 31);
        }
    }
    // gap 2 until no swap, then the insertion sort: a sort by key and position within each chain gives each element
    // its place after the gap-2 passes, then a sort by key and that place
    unsigned long long* b = a + s;
    for (int x = lane; x < m; x += 32) {
        scratch[x] = (unsigned short)(b[x] & 0xffff);
        b[x] = (b[x] & ~0xffffull) | (unsigned)x;
    }
    __syncwarp();
    warp_bitonic_sort(b, scratch, m);
    int n0 = 0, n1 = 0;  // elements of chains 0 and 1 seen so far
    for (int x0 = 0; x0 < m; x0 += 32) {
        int x = x0 + lane;
        int par = x < m ? (int)(b[x] & 1) : 0;
        unsigned b1 = __ballot_sync(0xffffffffu, x < m && par == 1), b0 = __ballot_sync(0xffffffffu, x < m && par == 0);
        unsigned below = (1u << lane) - 1;
        int rk = par ? n1 + __popc(b1 & below) : n0 + __popc(b0 & below);
        __syncwarp();
        if (x < m) b[x] = (b[x] & ~0xffffull) | (unsigned)(2 * rk + par);
        n0 += __popc(b0); n1 += __popc(b1);
    }
    __syncwarp();
    warp_bitonic_sort(b, scratch, m);
    for (int x = lane; x < m; x += 32) b[x] = (b[x] & ~0xffffull) | scratch[x];
    __syncwarp();
}

// ks_introsort of a[0, n) with lt(x, y) = (x >> 16) < (y >> 16), by a warp, to the same arrangement. Each
// partition runs in parallel: its left scan stops at the elements not below the pivot, its right scan at the
// elements not above it, and the k-th stops of the two scans swap while the left one comes first; all the stops
// can be found on the arrangement before the partition. The insertion sort at the end is stable: a sort by key
// and position. scratch: n entries. Returns false (a part changed) where bwa turns to comb sort: the caller then
// runs ks_introsort from the start.
__device__ bool warp_introsort_hi48(int n, unsigned long long* a, unsigned short* scratch) {
    int lane = threadIdx.x & 31;
    auto K = [](unsigned long long x) { return x >> 16; };
    if (n < 2) return true;
    if (n == 2) {
        if (lane == 0 && K(a[1]) < K(a[0])) { unsigned long long x = a[0]; a[0] = a[1]; a[1] = x; }
        __syncwarp();
        return true;
    }
    int d;
    for (d = 2; (1ul << d) < (unsigned long)n; ++d);
    int st_l[KS_STACK], st_r[KS_STACK], st_d[KS_STACK], top = 0;
    int s = 0, t = n - 1;
    d <<= 1;
    for (;;) {
        if (s < t) {
            if (--d == 0) {
                warp_combsort_hi48(a, s, t - s + 1, scratch);
                t = s;
                continue;
            }
            int i = s, j = t, k = i + ((j - i) >> 1) + 1;
            if (K(a[k]) < K(a[i])) {
                if (K(a[k]) < K(a[j])) k = j;
            } else k = K(a[j]) < K(a[i]) ? i : j;
            unsigned long long rp = a[k];
            __syncwarp();
            if (lane == 0 && k != t) { a[k] = a[t]; a[t] = rp; }
            __syncwarp();
            unsigned long long pk = K(rp);
            // right stops in [s + 1, t - 1], from the top: their positions in scratch, in scan order
            int nr = 0;
            for (int y0 = t - 1; y0 > s; y0 -= 32) {
                int y = y0 - lane;
                bool st = y > s && K(a[y]) <= pk;
                unsigned b = __ballot_sync(0xffffffffu, st);
                if (st) scratch[nr + __popc(b & ((1u << lane) - 1))] = (unsigned short)y;
                nr += __popc(b);
            }
            __syncwarp();
            // left stops in [s + 1, t], from the bottom: the first one, of rank kk, not before the kk-th right stop
            int nl = 0, iK = -1, kK = 0;
            for (int x0 = s + 1; x0 <= t && iK < 0; x0 += 32) {
                int x = x0 + lane;
                bool st = x <= t && K(a[x]) >= pk;
                unsigned b = __ballot_sync(0xffffffffu, st);
                int kk = nl + __popc(b & ((1u << lane) - 1));  // 0-based rank
                bool last = st && (kk >= nr || x >= scratch[kk]);
                unsigned lb = __ballot_sync(0xffffffffu, last);
                if (lb) {
                    int w = __ffs(lb) - 1;
                    iK = __shfl_sync(0xffffffffu, x, w);
                    kK = __shfl_sync(0xffffffffu, kk, w);
                }
                nl += __popc(b);
            }
            // the swaps of the stops before rank kK (all on positions the scans pass once)
            nl = 0;
            for (int x0 = s + 1; nl < kK; x0 += 32) {
                int x = x0 + lane;
                bool st = x <= t && K(a[x]) >= pk;
                unsigned b = __ballot_sync(0xffffffffu, st);
                int kk = nl + __popc(b & ((1u << lane) - 1));
                bool sw = st && kk < kK;
                unsigned long long u = 0, v = 0;
                int y = sw ? scratch[kk] : 0;
                if (sw) { u = a[x]; v = a[y]; }
                __syncwarp();
                if (sw) { a[x] = v; a[y] = u; }
                __syncwarp();
                nl += __popc(b);
            }
            i = kK == 0 ? iK : (iK < scratch[kK - 1] ? iK : scratch[kK - 1]);
            __syncwarp();
            if (lane == 0) { unsigned long long x = a[i]; a[i] = a[t]; a[t] = x; }
            __syncwarp();
            if (i - s > t - i) {
                if (i - s > 16) { st_l[top] = s; st_r[top] = i - 1; st_d[top] = d; ++top; }
                s = t - i > 16 ? i + 1 : t;
            } else {
                if (t - i > 16) { st_l[top] = i + 1; st_r[top] = t; st_d[top] = d; ++top; }
                t = i - s > 16 ? i - 1 : s;
            }
        } else {
            if (top == 0) break;
            --top; s = st_l[top]; t = st_r[top]; d = st_d[top];
        }
    }
    // the final insertion sort: by key, then position
    for (int x = lane; x < n; x += 32) {
        scratch[x] = (unsigned short)(a[x] & 0xffff);
        a[x] = (a[x] & ~0xffffull) | (unsigned)x;
    }
    __syncwarp();
    warp_bitonic_sort(a, scratch, n);
    for (int x = lane; x < n; x += 32) a[x] = (a[x] & ~0xffffull) | scratch[x];
    __syncwarp();
    return true;
}

// The order of key[t] (t < n) among the n keys, for the warp: out[rank] = val[t]. Returns false when two keys
// are equal (out is then not a permutation): then the order of an unstable sort depends on how it runs. Long lists
// sort with warp_bitonic_sort, which leaves key[0, n) sorted (callers rebuild it).
__device__ bool warp_rank_sort(unsigned long long* key, const unsigned short* val, int n, unsigned short* out) {
    int lane = threadIdx.x & 31;
    if (n > 128) {
        for (int t = lane; t < n; t += 32) out[t] = val[t];
        __syncwarp();
        return warp_bitonic_sort(key, out, n);
    }
    bool tie = false;
    for (int t = lane; t < n; t += 32) {
        unsigned long long k = key[t];
        int r = 0, eq = 0;
        for (int u = 0; u < n; ++u) {
            unsigned long long v = key[u];
            r += v < k;
            eq += v == k;
        }
        tie |= eq > 1;
        if (eq == 1) out[r] = val[t];
    }
    tie = __any_sync(0xffffffffu, tie);
    __syncwarp();
    return !tie;
}

// mem_sort_dedup_patch with query = 0 on order[0, n), in full; sets rorder; returns the new n. ties: two regions
// of the list are known to end at the same position
__device__ int rescue_dedup_full(const PeCtx& c, RescueList& L, int n, bool ties = false) {
    int lane = threadIdx.x & 31;
    if (n <= 1) {
        if (n == 1 && lane == 0) L.rorder[0] = L.order[0];
        __syncwarp();
        return n;
    }
    for (int t = lane; t < n; t += 32) {
        int e = L.order[t];
        L.key[t] = (unsigned long long)L.re[e] << 16 | (unsigned)e;
        L.nc1[e] = 1;
    }
    __syncwarp();
    // by end: with distinct ends any sort gives bwa's order (keys and indices in rorder, then back to key)
    for (int t = lane; t < n; t += 32) L.rorder[t] = (unsigned short)L.order[t];
    __syncwarp();
    for (int t = lane; t < n; t += 32) L.key[t] = (unsigned long long)L.re[L.rorder[t]];  // ends only
    __syncwarp();
    unsigned short* tmp = L.order;  // order is rebuilt below
    bool distinct = !ties && n <= RANK_SORT_MAX && warp_rank_sort(L.key, L.rorder, n, tmp);  // ties: known to fail
    for (int t = lane; t < n; t += 32) {
        int e = distinct ? tmp[t] : L.rorder[t];
        L.key[t] = (unsigned long long)L.re[e] << 16 | (unsigned)e;
    }
    __syncwarp();
    if (!distinct && !warp_introsort_hi48(n, L.key, tmp)) {
        for (int t = lane; t < n; t += 32) {
            int e = L.rorder[t];
            L.key[t] = (unsigned long long)L.re[e] << 16 | (unsigned)e;
        }
        __syncwarp();
        if (lane == 0)
            ks_introsort(n, L.key, [](unsigned long long x, unsigned long long y) { return (x >> 16) < (y >> 16); });
    }
    __syncwarp();
    float mlr = c.mask_level_redun;
    const unsigned long long* key = L.key;
    for (int i = 1; i < n; ++i) {
        int p = (int)(key[i] & 0xffff), p1 = (int)(key[i - 1] & 0xffff);
        if (L.rid[p] != L.rid[p1] || L.rb[p] >= L.re[p1] + c.max_chain_gap) continue;
        for (int jb = i - 1; jb >= 0; jb -= 32) {  // q from i - 1 down, 32 at a time
            int j = jb - lane, q = j >= 0 ? (int)(key[j] & 0xffff) : 0;
            bool in = j >= 0 && L.rid[p] == L.rid[q] && L.rb[p] < L.re[q] + c.max_chain_gap;
            bool red = in && L.qe[q] != L.qb[q] && rescue_redundant(L, q, p, mlr);
            bool stop = red && L.score[p] < L.score[q];
            unsigned brk = __ballot_sync(0xffffffffu, !in);
            int lim = brk ? __ffs(brk) - 1 : 32;
            unsigned below = lim == 32 ? 0xffffffffu : (1u << lim) - 1;
            unsigned sm = __ballot_sync(0xffffffffu, stop) & below;
            int end = sm ? __ffs(sm) - 1 : lim;
            __syncwarp();
            if (red && lane < end) L.qe[q] = L.qb[q];  // q redundant: removed
            if (sm && lane == 0) L.qe[p] = L.qb[p];   // p redundant: removed, and its scan ends
            __syncwarp();
            if (sm || lim < 32) break;
        }
    }
    for (int t = lane; t < n; t += 32) L.rorder[t] = (unsigned short)(key[t] & 0xffff);
    __syncwarp();
    int m = warp_compact(L.rorder, n, [&](unsigned short x) { return rescue_alive(L, x); });
    // mem_ars, packed in a key (score down, then rb, then qb); with distinct keys any sort gives bwa's order
    bool packed = m <= RANK_SORT_MAX;
    for (int t = lane; t < m; t += 32) {
        int e = L.rorder[t];
        packed &= L.score[e] >= 0 && L.score[e] < 0x10000 && L.rb[e] >= 0 && L.rb[e] < (1ll << 34) && L.qb[e] >= 0 &&
                  L.qb[e] < 0x4000;
        L.key[t] = (unsigned long long)(0xffff - L.score[e]) << 48 | (unsigned long long)L.rb[e] << 14 |
                   (unsigned)L.qb[e];
    }
    packed = __all_sync(0xffffffffu, packed);
    __syncwarp();
    if (!packed || !warp_rank_sort(L.key, L.rorder, m, L.order)) {
        for (int t = lane; t < m; t += 32) L.order[t] = L.rorder[t];
        __syncwarp();
        if (lane == 0)
            ks_introsort(m, L.order, [&](unsigned short x, unsigned short y) { return rescue_ars_lt(L, x, y); });
        __syncwarp();
    }
    for (int t = lane + 1; t < m; t += 32) {  // the same score, rb and qb as the one before: removed
        int x = L.order[t], y = L.order[t - 1];
        if (L.score[x] == L.score[y] && L.rb[x] == L.rb[y] && L.qb[x] == L.qb[y]) L.qe[x] = L.qb[x];
    }
    __syncwarp();
    // order[0] stays, as in bwa
    int first = L.order[0];
    int k = warp_compact(L.order, m, [&](unsigned short x) { return x == first || rescue_alive(L, x); });
    warp_compact(L.rorder, m, [&](unsigned short x) { return x == first || rescue_alive(L, x); });
    return k;
}

// mem_patch_reg up to the global alignment: whether a and b could be merged
__device__ __forceinline__ bool patch_maybe(const Opt& o, long long l_pac, long long arb, long long are, int aqb,
                                            int aqe, long long brb, long long bre, int bqb, int bqe) {
    if (arb < l_pac && brb >= l_pac) return false;
    if (aqb >= bqb || aqe >= bqe || are >= bre) return false;
    int w = (int)((are - brb) - (aqe - bqb));
    w = w > 0 ? w : -w;
    double r = (double)(are - brb) / (bre - arb) - (double)(aqe - bqb) / (bqe - aqb);
    r = r > 0. ? r : -r;
    if (are < brb || aqe < bqb) return !(w > o.w << 1 || r >= PATCH_MAX_R_BW);
    return !(w > o.w << 2 || r >= PATCH_MAX_R_BW * 2);
}

// The regions in the order src[0, k) (indices of a[0, n)), moved in place; a warp copies a region at a time
// (lane l its int l). fl: n bytes of scratch.
__device__ void warp_permute_regs(Reg* a, const unsigned short* src, int k, int n, unsigned char* fl) {
    const int W = sizeof(Reg) / 4;
    int lane = threadIdx.x & 31;
    int* ai = (int*)a;
    for (int t = lane; t < n; t += 32) fl[t] = 0;  // bit 0: content needed by a slot, bit 1: slot done
    __syncwarp();
    for (int t = lane; t < k; t += 32) fl[src[t]] |= 1;
    __syncwarp();
    // chains: from a slot whose own content nobody needs, along the slots that it empties
    for (int d = 0; d < k; ++d) {
        if (fl[d] & 3) continue;
        int cur = d;
        for (;;) {
            int s = src[cur];
            if (lane < W) ai[(long long)cur * W + lane] = ai[(long long)s * W + lane];
            fl[cur] |= 2;
            if (s >= k) break;
            cur = s;
        }
        __syncwarp();
    }
    // cycles among the slots left
    for (int d = 0; d < k; ++d) {
        if (fl[d] & 2) continue;
        int v = lane < W ? ai[(long long)d * W + lane] : 0;
        int cur = d;
        for (;;) {
            int s = src[cur];
            fl[cur] |= 2;
            if (s == d) {
                if (lane < W) ai[(long long)cur * W + lane] = v;
                break;
            }
            if (lane < W) ai[(long long)cur * W + lane] = ai[(long long)s * W + lane];
            cur = s;
        }
        __syncwarp();
    }
    __syncwarp();
}

// dedup_regions for the listed reads, a warp per read: the fields the dedup reads sit in shared memory (n_cap
// regions per warp), the sorts run on keys (a rank sort when the keys are distinct, else bwa's introsort on the
// keys, which makes the comparisons of the sort of the regions), and the regions move once, at the end.
extern "C" __global__ void dedup_regions_warp(int n_list, const int* list, const unsigned char* seqs,
                                              const long long* off, const long long* rstart, int* n_reg, Reg* regs,
                                              const unsigned char* pac, long long l_pac,
                                              const unsigned char* ctg_alt, const signed char* mat, const int* iopt,
                                              int max_chain_gap, float mask_level_redun, int* err, int n_cap) {
    extern __shared__ __align__(16) unsigned char dd_sm[];
    int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= n_list) return;
    unsigned char* sm = dd_sm + (size_t)wib * n_cap * 45;
    long long *rb = (long long*)sm, *re = rb + n_cap;
    unsigned long long* key = (unsigned long long*)(re + n_cap);
    int *qb = (int*)(key + n_cap), *qe = qb + n_cap, *rid = qe + n_cap, *score = rid + n_cap;
    unsigned short *order = (unsigned short*)(score + n_cap), *rorder = order + n_cap;
    unsigned char* fl = (unsigned char*)(rorder + n_cap);
    Opt o;
    load_opt(o, mat, iopt);
    int r = list[w];
    Reg* a = regs + rstart[r];
    int n = n_reg[r];
    const unsigned char* query = seqs + off[r];
    for (int t = lane; t < n; t += 32) {
        Reg& x = a[t];
        rb[t] = x.rb; re[t] = x.re; qb[t] = x.qb; qe[t] = x.qe; rid[t] = x.rid; score[t] = x.score;
        x.n_comp = 1;
        key[t] = (unsigned long long)x.re;
        rorder[t] = (unsigned short)t;
    }
    __syncwarp();
    // mem_ars2: by end
    bool distinct = n <= RANK_SORT_MAX && warp_rank_sort(key, rorder, n, order);
    for (int t = lane; t < n; t += 32) {
        int e = distinct ? order[t] : t;
        key[t] = (unsigned long long)re[e] << 16 | (unsigned)e;
    }
    __syncwarp();
    if (!distinct && lane == 0)
        ks_introsort(n, key, [](unsigned long long x, unsigned long long y) { return (x >> 16) < (y >> 16); });
    __syncwarp();
    bool fail = false;
    for (int i = 1; i < n && !fail; ++i) {
        int p = (int)(key[i] & 0xffff), p1 = (int)(key[i - 1] & 0xffff);
        if (rid[p] != rid[p1] || rb[p] >= re[p1] + max_chain_gap) continue;
        for (int jb = i - 1; jb >= 0;) {  // q from i - 1 down, 32 at a time; a patch changes p and restarts
            int j = jb - lane, q = j >= 0 ? (int)(key[j] & 0xffff) : 0;
            bool in = j >= 0 && rid[p] == rid[q] && rb[p] < re[q] + max_chain_gap;
            bool alive = in && qe[q] != qb[q], red = false, pc = false;
            if (alive) {
                long long orr = re[q] - rb[p];
                long long oq = qb[q] < qb[p] ? qe[q] - qb[p] : qe[p] - qb[q];
                long long mr = re[q] - rb[q] < re[p] - rb[p] ? re[q] - rb[q] : re[p] - rb[p];
                long long mq = qe[q] - qb[q] < qe[p] - qb[p] ? qe[q] - qb[q] : qe[p] - qb[p];
                red = orr > mask_level_redun * mr && oq > mask_level_redun * mq;
                pc = !red && rb[q] < rb[p] &&
                     patch_maybe(o, l_pac, rb[q], re[q], qb[q], qe[q], rb[p], re[p], qb[p], qe[p]);
            }
            bool stop = red && score[p] < score[q];
            unsigned brk = __ballot_sync(0xffffffffu, !in);
            int lim = brk ? __ffs(brk) - 1 : 32;
            unsigned below = lim == 32 ? 0xffffffffu : (1u << lim) - 1;
            unsigned ev = __ballot_sync(0xffffffffu, stop || pc) & below;
            int end = ev ? __ffs(ev) - 1 : lim;
            __syncwarp();
            if (red && lane < end) qe[q] = qb[q];  // q redundant: removed
            __syncwarp();
            if (!ev) {
                if (lim < 32) break;
                jb -= 32;
                continue;
            }
            int qv = (int)(key[jb - end] & 0xffff);
            if (__shfl_sync(0xffffffffu, stop, end)) {  // p redundant: removed, and its scan ends
                if (lane == 0) qe[p] = qb[p];
                __syncwarp();
                break;
            }
            // a patch candidate: the global alignment, by lane 0
            int sc = 0, pw = 0;
            if (lane == 0) {
                unsigned char qbuf[MAX_LEN], rbuf[PATCH_CAP];
                int eh_h[MAX_LEN + 2], eh_e[MAX_LEN + 2];
                Reg aq = a[qv], bp = a[p];
                sc = patch_reg(o, l_pac, pac, query, aq, bp, &pw, qbuf, rbuf, eh_h, eh_e);
                if (sc > 0) {
                    Reg& P = a[p];
                    P.n_comp += aq.n_comp + 1;
                    P.seedcov = P.seedcov > aq.seedcov ? P.seedcov : aq.seedcov;
                    P.sub = P.sub > aq.sub ? P.sub : aq.sub;
                    P.csub = P.csub > aq.csub ? P.csub : aq.csub;
                    P.qb = aq.qb; P.rb = aq.rb;
                    P.truesc = P.score = sc;
                    P.w = pw;
                    a[qv].qb = aq.qe;
                    qb[p] = aq.qb; rb[p] = aq.rb; score[p] = sc;
                    qb[qv] = qe[qv];
                }
            }
            sc = __shfl_sync(0xffffffffu, sc, 0);
            __syncwarp();
            if (sc < 0) { fail = true; break; }
            jb -= end + 1;
        }
    }
    if (fail) {
        if (lane == 0) { atomicExch(err, 1); n_reg[r] = 0; }
        return;
    }
    for (int t = lane; t < n; t += 32) rorder[t] = (unsigned short)(key[t] & 0xffff);
    __syncwarp();
    int m = warp_compact(rorder, n, [&](unsigned short x) { return qe[x] > qb[x]; });
    // mem_ars, packed in a key (score down, then rb, then qb)
    bool packed = m <= RANK_SORT_MAX;
    for (int t = lane; t < m; t += 32) {
        int e = rorder[t];
        packed &= score[e] >= 0 && score[e] < 0x10000 && rb[e] >= 0 && rb[e] < (1ll << 34) && qb[e] >= 0 &&
                  qb[e] < 0x4000;
        key[t] = (unsigned long long)(0xffff - score[e]) << 48 | (unsigned long long)rb[e] << 14 | (unsigned)qb[e];
    }
    packed = __all_sync(0xffffffffu, packed);
    __syncwarp();
    if (!packed || !warp_rank_sort(key, rorder, m, order)) {
        for (int t = lane; t < m; t += 32) order[t] = rorder[t];
        __syncwarp();
        if (lane == 0)
            ks_introsort(m, order, [&](unsigned short x, unsigned short y) {
                return score[x] > score[y] ||
                       (score[x] == score[y] && (rb[x] < rb[y] || (rb[x] == rb[y] && qb[x] < qb[y])));
            });
        __syncwarp();
    }
    for (int t = lane + 1; t < m; t += 32) {  // the same score, rb and qb as the one before: removed
        int x = order[t], y = order[t - 1];
        if (score[x] == score[y] && rb[x] == rb[y] && qb[x] == qb[y]) qe[x] = qb[x];
    }
    __syncwarp();
    int first = order[0];
    int k = m ? warp_compact(order, m, [&](unsigned short x) { return x == first || qe[x] > qb[x]; }) : 0;
    warp_permute_regs(a, order, k, n, fl);
    for (int t = lane; t < k; t += 32)
        if (a[t].rid >= 0 && ctg_alt[a[t].rid]) a[t].is_alt = 1;
    if (lane == 0) n_reg[r] = k;
}

// The dedup after hit e joins the deduplicated list order[0, n) (n >= 1), incrementally; returns the new n, or
// -1 when an order is not unique (the caller then inserts e and dedups in full).
__device__ int rescue_dedup_add(const PeCtx& c, RescueList& L, int n, int e) {
    int lane = threadIdx.x & 31;
    float mlr = c.mask_level_redun;
    long long gap = c.max_chain_gap;
    bool tie = false;
    int below = 0;  // regions ending before e
    long long maxlen = 0;
    int pa = 0;  // regions before e in mem_ars order
    for (int t = lane; t < n; t += 32) {
        int x = L.order[t];
        tie |= L.re[x] == L.re[e] || (L.score[x] == L.score[e] && L.rb[x] == L.rb[e] && L.qb[x] == L.qb[e]);
        below += L.re[x] < L.re[e];
        pa += rescue_ars_lt(L, x, e);
        maxlen = L.re[x] - L.rb[x] > maxlen ? L.re[x] - L.rb[x] : maxlen;
        L.nc1[x] = 1;  // as the dedup sets n_comp (the full dedup after a tie sets it too)
    }
    if (__any_sync(0xffffffffu, tie)) return -1;
    below = __reduce_add_sync(0xffffffffu, below);
    pa = __reduce_add_sync(0xffffffffu, pa);
    int rem = 0, rem_b = 0, rem_a = 0;  // regions removed: all, ending before e, before e in mem_ars order
    for (int o = 16; o; o >>= 1) {
        long long v = __shfl_xor_sync(0xffffffffu, maxlen, o);
        maxlen = v > maxlen ? v : maxlen;
    }
    L.nc1[e] = 1;
    __syncwarp();
    int ib = below;
    bool e_alive = true;
    // e's own scan back over rorder[ib - 1], rorder[ib - 2], ...
    if (ib > 0) {
        int p1 = L.rorder[ib - 1];
        if (!(L.rid[e] != L.rid[p1] || L.rb[e] >= L.re[p1] + gap)) {
            for (int jb = ib - 1; jb >= 0; jb -= 32) {
                int j = jb - lane, q = j >= 0 ? L.rorder[j] : 0;
                bool in = j >= 0 && L.rid[e] == L.rid[q] && L.rb[e] < L.re[q] + gap;
                bool red = in && rescue_redundant(L, q, e, mlr);
                bool stop = red && L.score[e] < L.score[q];
                unsigned brk = __ballot_sync(0xffffffffu, !in);
                int lim = brk ? __ffs(brk) - 1 : 32;
                unsigned bl = lim == 32 ? 0xffffffffu : (1u << lim) - 1;
                unsigned sm = __ballot_sync(0xffffffffu, stop) & bl;
                int end = sm ? __ffs(sm) - 1 : lim;
                __syncwarp();
                bool gone = red && lane < end;
                if (gone) L.qe[q] = L.qb[q];
                int g = __popc(__ballot_sync(0xffffffffu, gone));
                rem += g; rem_b += g;
                rem_a += __popc(__ballot_sync(0xffffffffu, gone && rescue_ars_lt(L, q, e)));
                __syncwarp();
                if (sm) { e_alive = false; break; }
                if (lim < 32) break;
            }
        }
    }
    // the scans of the regions after e that reach e (same contig all the way, start before e's end + gap)
    if (e_alive) {
        for (int kb = ib; kb < n; kb += 32) {
            int k = kb + lane, p = k < n ? L.rorder[k] : 0;  // rorder[k] follows e
            bool same = k < n && L.rid[p] == L.rid[e];
            unsigned run = __ballot_sync(0xffffffffu, !same);
            int lim = run ? __ffs(run) - 1 : 32;  // the contig changes there: no later scan passes it
            bool reach = lane < lim && L.rb[p] < L.re[e] + gap;
            bool red = reach && rescue_redundant(L, e, p, mlr);
            bool kill_e = red && L.score[p] >= L.score[e];
            unsigned ke = __ballot_sync(0xffffffffu, kill_e);
            int end = ke ? __ffs(ke) - 1 : 32;
            __syncwarp();
            bool gone = red && !kill_e && lane < end;
            if (gone) L.qe[p] = L.qb[p];  // p redundant with e: removed
            rem += __popc(__ballot_sync(0xffffffffu, gone));
            rem_a += __popc(__ballot_sync(0xffffffffu, gone && rescue_ars_lt(L, p, e)));
            __syncwarp();
            if (ke) { e_alive = false; break; }
            if (lim < 32) break;
            bool far = k >= n || L.re[p] - maxlen >= L.re[e] + gap;  // no later region starts early enough
            if (__all_sync(0xffffffffu, far)) break;
        }
    }
    if (!e_alive) L.qe[e] = L.qb[e];
    __syncwarp();
    int m = n;
    if (rem) {
        m = warp_compact(L.order, n, [&](unsigned short x) { return rescue_alive(L, x); });
        warp_compact(L.rorder, n, [&](unsigned short x) { return rescue_alive(L, x); });
    }
    if (e_alive) {
        warp_insert(L.order, m, pa - rem_a, (unsigned short)e);
        warp_insert(L.rorder, m, below - rem_b, (unsigned short)e);
        ++m;
    }
    return m;
}

// The regions of the list in order, written back to the store (through this warp's scratch)
__device__ void rescue_write(RescueList& L, int n, Reg* store, Reg* scratch) {
    int lane = threadIdx.x & 31;
    const int W = sizeof(Reg) / 4;
    int* si = (int*)scratch;
    int* gi = (int*)store;
    const int N = n * W, U = 8;
    for (int u0 = lane; u0 < N; u0 += 32 * U) {  // all the words of all the regions, U loads in flight per lane
        int v[U];
#pragma unroll
        for (int j = 0; j < U; ++j) {
            int u = u0 + 32 * j, t = u / W;
            v[j] = u < N ? gi[L.order[t] * W + (u - t * W)] : 0;
        }
#pragma unroll
        for (int j = 0; j < U; ++j)
            if (u0 + 32 * j < N) si[u0 + 32 * j] = v[j];
    }
    __syncwarp();
    for (int t = lane; t < n; t += 32)
        if (L.nc1[L.order[t]]) scratch[t].n_comp = 1;
    __syncwarp();
    for (int u0 = lane; u0 < N; u0 += 32 * U) {
        int v[U];
#pragma unroll
        for (int j = 0; j < U; ++j) v[j] = u0 + 32 * j < N ? si[u0 + 32 * j] : 0;
#pragma unroll
        for (int j = 0; j < U; ++j)
            if (u0 + 32 * j < N) gi[u0 + 32 * j] = v[j];
    }
    __syncwarp();
}

struct RescueState {
    int n, s_used, dirty;
    int post;  // the list is the output of a dedup here: rorder valid, sorted, no duplicates
    int ties;  // (when post) two regions end at the same position
};

// mem_matesw of region x of read i (its index j among the regions rescue starts from) into the list;
// returns 1 when the plan left out a job this needs
__device__ int matesw_list(const PeCtx& c, const Pes* pes, const Reg& x, int i, int j, int l_ms, RescueList& L,
                           RescueState& st, int s_room, Reg* store, const SwJob* jobs, const SwOut* res,
                           long long* ptr, long long jend, int* err) {
    int lane = threadIdx.x & 31;
    long long l_pac = c.l_pac;
    // the next job and its result, loaded now: they arrive during the scan below
    long long q0 = *ptr;
    SwJob jpre;
    SwOut apre;
    if (q0 < jend) { jpre = jobs[q0]; apre = res[q0]; }
    unsigned sk = 0;
    int lo[4], hi[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        sk |= (pes[r].failed ? 1u : 0u) << r;
        lo[r] = pes[r].low; hi[r] = pes[r].high;
    }
    // mem_matesw skips the orientations with a region of the list in the insert size range
    long long xb = x.rb, flip = (l_pac << 1) - 1;
    int xr = xb >= l_pac;
    for (int t = lane; t < st.n; t += 32) {
        long long b2 = L.rb[L.order[t]];
        bool same = (b2 >= l_pac) == xr;  // infer_dir
        long long p2 = same ? b2 : flip - b2;
        long long dist = p2 > xb ? p2 - xb : xb - p2;
        int r = (same ? 0 : 1) ^ (p2 > xb ? 0 : 3);
        int l = r == 0 ? lo[0] : r == 1 ? lo[1] : r == 2 ? lo[2] : lo[3];
        int h = r == 0 ? hi[0] : r == 1 ? hi[1] : r == 2 ? hi[2] : hi[3];
        if (dist >= l && dist <= h) sk |= 1u << r;
    }
    sk = __reduce_or_sync(0xffffffffu, sk);
    if (sk == 15) return 0;
    int n_sw = 0, rid_keep = -1;
    for (int r = 0; r < 4; ++r) {
        if (sk >> r & 1) continue;
        int is_rev = (r >> 1 != (r & 1));
        long long rb, re;
        bool done = false;  // this orientation's dedup is done
        matesw_window(c, pes, x, l_ms, r, &rb, &re, &rid_keep);
        if (x.rid == rid_keep && re - rb >= c.oo.min_seed_len) {
            int key = i << 20 | j << 2 | r;
            long long q = *ptr;
            SwJob jq;
            SwOut aln;
            for (;; ++q) {  // the job and its result loaded together
                if (q >= jend) return 1;
                if (q == q0) { jq = jpre; aln = apre; }
                else { jq = jobs[q]; aln = res[q]; }
                if (jq.key >= key) break;
            }
            *ptr = q;
            if (jq.key != key || jq.rb != rb || jq.re != re) return 1;
            if (aln.score >= c.oo.min_seed_len && aln.qb >= 0) {
                if (st.s_used >= s_room) { atomicExch(err, 3); return 0; }
                Reg b;
                memset(&b, 0, sizeof(Reg));
                b.rid = x.rid; b.is_alt = x.is_alt;
                b.qb = is_rev ? l_ms - (aln.qe + 1) : aln.qb;
                b.qe = is_rev ? l_ms - aln.qb : aln.qe + 1;
                b.rb = is_rev ? (l_pac << 1) - (rb + aln.te + 1) : rb + aln.tb;
                b.re = is_rev ? (l_pac << 1) - (rb + aln.tb) : rb + aln.te + 1;
                b.score = aln.score; b.csub = aln.score2; b.secondary = -1;
                long long rl = b.re - b.rb, ql = b.qe - b.qb;
                b.seedcov = (int)((rl < ql ? rl : ql) >> 1);
                int e = st.s_used++;
                if (lane == 0) { store[e] = b; rescue_put(L, e, b); }
                __syncwarp();
                st.dirty = 1;
                int m = st.post && !st.ties && st.n >= 1 ? rescue_dedup_add(c, L, st.n, e) : -1;
                if (m >= 0) {
                    st.n = m;
                    done = true;
                } else {  // insert before the first region of lower score, as bwa does
                    int pos = st.n;
                    for (int t0 = 0; t0 < st.n; t0 += 32) {
                        int t = t0 + lane;
                        unsigned bal = __ballot_sync(0xffffffffu, t < st.n && L.score[L.order[t]] < b.score);
                        if (bal) { pos = t0 + __ffs(bal) - 1; break; }
                    }
                    warp_insert(L.order, st.n, pos, (unsigned short)e);
                    ++st.n;
                    st.post = 0;
                }
            }
            ++n_sw;
        }
        if (n_sw && !done) {  // bwa dedups after each SW, hit or not
            if (st.n > 1) st.dirty = 1;
            if (st.post) {  // no change but n_comp
                if (st.n > 1)
                    for (int t = lane; t < st.n; t += 32) L.nc1[L.order[t]] = 1;
                __syncwarp();
            } else {
                st.n = rescue_dedup_full(c, L, st.n, st.ties);
                st.post = 1;
                st.ties = rescue_end_ties(L, st.n);
            }
        }
    }
    return 0;
}

// mem_sam_pe, part 1: mate rescue of the listed pairs, one warp per pair (persistent warps taking pairs from
// *head in list order). Regions to rescue from: as before rescue (rstart0, n_reg0, regs0); hits go to regs (room
// reg_cap, count n_reg). Dynamic shared memory: the list of one read, s_cap regions at most.
extern "C" __global__ void pe_rescue_warp(int n_list, const int* plist, int* head, const long long* rstart0,
                                          const int* n_reg0, const Reg* regs0, const long long* rstart, int* n_reg,
                                          const int* reg_cap, Reg* regs, const int* lens, const Pes* pes_all,
                                          const int* pair_batch, long long l_pac, const long long* ctg_off,
                                          const long long* ctg_len, int n_ctg, const signed char* mat,
                                          const int* iopt, const int* ioo, const float* foo, double coef_fac,
                                          const int* ipe, float mask_level_redun, const long long* jstart,
                                          const SwJob* jobs, const SwOut* res, int* redo, int* err,
                                          Reg* wscratch, int s_cap) {
    extern __shared__ __align__(16) unsigned char rescue_sm[];
    int lane = threadIdx.x & 31;
    PeCtx c;
    pe_ctx(c, mat, iopt, ioo, foo, coef_fac, ipe, mask_level_redun, 0, l_pac, ctg_off, ctg_len, n_ctg);
    RescueList L = rescue_list(rescue_sm, s_cap);
    Reg* scratch = wscratch + (long long)blockIdx.x * s_cap;
    for (;;) {
        int li = 0;
        if (lane == 0) li = atomicAdd(head, 1);
        li = __shfl_sync(0xffffffffu, li, 0);
        if (li >= n_list) break;
        long long p = plist[li];
        const Pes* pes = pes_all + 4 * pair_batch[p];
        long long ptr = jstart[p], jend = jstart[p + 1];
        bool missing = false;
        for (int i = 0; i < 2 && !missing; ++i) {
            long long rd = 2 * p + i, rm = 2 * p + !i;
            const Reg* a = regs0 + rstart0[rd];
            Reg* store = regs + rstart[rm];
            int na = n_reg0[rd], nb = 0, room = reg_cap[rm];
            RescueState st;
            st.n = st.s_used = n_reg[rm]; st.dirty = st.post = st.ties = 0;
            for (int t = lane; t < st.n; t += 32) { rescue_put(L, t, store[t]); L.order[t] = (unsigned short)t; }
            __syncwarp();
            int min_sc = na ? a[0].score - c.pen_unpaired : 0;
            for (int kb = 0; kb < na && nb < c.max_matesw && !missing; kb += 32) {  // 32 scores tested at a time
                unsigned ok = __ballot_sync(0xffffffffu, kb + lane < na && a[kb + lane].score >= min_sc);
                for (; ok && nb < c.max_matesw; ok &= ok - 1) {
                    Reg x = a[kb + __ffs(ok) - 1];
                    if (matesw_list(c, pes, x, i, nb, lens[rm], L, st, room, store, jobs, res, &ptr, jend, err)) {
                        missing = true;
                        break;
                    }
                    ++nb;
                }
            }
            if (!missing && st.dirty) {  // the list changed: write it back
                rescue_write(L, st.n, store, scratch);
                if (lane == 0) n_reg[rm] = st.n;
            }
            __syncwarp();
        }
        if (lane == 0) redo[p] = missing ? 1 : 0;
    }
}

// mem_sam_pe, part 2 (after pe_rescue), for pair p: primary hits, pairing, MAPQ, and the jobs of each read at
// jroom[r]: records, XA entries, then its mate-info job. scratch: per pair at sstart[p] (bytes). With WARP, all
// lanes of a warp run it (the same steps, the same writes) and share mem_pair's loop.
template <bool WARP>
__device__ void pe_pair_one(long long p, int n_pairs, long long first_pair, const long long* rstart, const int* n_reg,
                                   Reg* regs, const Pes* pes_all, const int* pair_batch, long long l_pac,
                                   const long long* ctg_off, const signed char* mat, const int* iopt, const int* ioo,
                                   const float* foo, double coef_fac, const int* ipe, unsigned char* scratch,
                                   const long long* sstart, const long long* jroom, Job* jobs, int* n_jobs,
                                   int* n_rec, const unsigned char* sorted) {    PeCtx c;
    load_opt(c.o, mat, iopt);
    load_out_opt(c.oo, ioo, foo, coef_fac);
    c.pen_unpaired = ipe[0]; c.max_matesw = ipe[1]; c.max_chain_gap = ipe[2]; c.flag = ipe[3];
    c.l_pac = l_pac; c.ctg_off = ctg_off;
    long long rd[2] = {2 * p, 2 * p + 1};
    Reg* a[2] = {regs + rstart[rd[0]], regs + rstart[rd[1]]};
    int na[2] = {n_reg[rd[0]], n_reg[rd[1]]};
    const Pes* pes = pes_all + 4 * pair_batch[p];
    long long id = first_pair + p;
    int* z = (int*)(scratch + sstart[p]);
    Pair64* v = (Pair64*)(z + 2 * (na[0] + na[1]) + 4);
    int n_pri[2];
    int lane = WARP ? threadIdx.x & 31 : 0;
    for (int i = 0; i < 2; ++i) {  // the warp version uses v (free until mem_pair) for the primaries' spans
        n_pri[i] = WARP && sorted[rd[i]] ? mark_primary_se_warp(c.o, c.oo.mask_level, na[i], a[i], z, (int2*)v)
                                         : mark_primary_se(c.o, c.oo.mask_level, na[i], a[i], id << 1 | i, z,
                                                           sorted[rd[i]]);
    }
    {
        Job* jb[2] = {jobs + jroom[rd[0]], jobs + jroom[rd[1]]};
        int nj[2] = {0, 0}, nr[2] = {0, 0};
        int extra_flag = 1, zz[2], o = 0, subo = 0, n_sub = 0, paired = 0;
        if (!(c.flag & MEM_F_NOPAIRING) && n_pri[0] && n_pri[1] &&
            (o = WARP ? mem_pair_warp(c, pes, a, id, &subo, &n_sub, zz, n_pri, v, z)
                      : mem_pair_dev(c, pes, a, id, &subo, &n_sub, zz, n_pri, v)) > 0) {
            int is_multi[2];
            for (int i = 0; i < 2; ++i) {
                if (WARP) {  // another primary hit above T
                    bool any = false;
                    for (int j = 1 + lane; j < n_pri[i] && !any; j += 32)
                        any = a[i][j].secondary < 0 && a[i][j].score >= c.oo.T;
                    is_multi[i] = __any_sync(0xffffffffu, any);
                } else {
                    int j;
                    for (j = 1; j < n_pri[i]; ++j)
                        if (a[i][j].secondary < 0 && a[i][j].score >= c.oo.T) break;
                    is_multi[i] = j < n_pri[i] ? 1 : 0;
                }
            }
            if (!is_multi[0] && !is_multi[1]) paired = 1;
        }
        if (paired) {
            int q_se[2];
            int score_un = a[0][0].score + a[1][0].score - c.pen_unpaired;
            subo = subo > score_un ? subo : score_un;
            int q_pe = raw_mapq(o - subo, c.o.a);
            if (n_sub > 0) q_pe -= (int)(4.343 * log((double)(n_sub + 1)) + .499);
            if (q_pe < 0) q_pe = 0;
            if (q_pe > 60) q_pe = 60;
            q_pe = (int)(q_pe * (1. - .5 * (a[0][0].frac_rep + a[1][0].frac_rep)) + .499);
            if (o > score_un) {
                Reg* cc[2] = {&a[0][zz[0]], &a[1][zz[1]]};
                for (int i = 0; i < 2; ++i) {
                    if (cc[i]->secondary >= 0) { cc[i]->sub = a[i][cc[i]->secondary].score; cc[i]->secondary = -2; }
                    q_se[i] = approx_mapq_se(c.o, c.oo, *cc[i]);
                }
                for (int i = 0; i < 2; ++i)
                    q_se[i] = q_se[i] > q_pe ? q_se[i] : q_pe < q_se[i] + 40 ? q_pe : q_se[i] + 40;
                extra_flag |= 2;
                for (int i = 0; i < 2; ++i) {
                    int cap = raw_mapq(cc[i]->score - cc[i]->csub, c.o.a);
                    q_se[i] = q_se[i] < cap ? q_se[i] : cap;
                }
            } else {
                zz[0] = zz[1] = 0;
                q_se[0] = approx_mapq_se(c.o, c.oo, a[0][0]);
                q_se[1] = approx_mapq_se(c.o, c.oo, a[1][0]);
            }
            for (int i = 0; i < 2; ++i) {
                int k = a[i][zz[i]].secondary_all;
                if (k >= 0 && k < n_pri[i]) {
                    if (WARP) __syncwarp();
                    for (int j = lane; j < na[i]; j += WARP ? 32 : 1)  // each j tests and sets its own field
                        if (a[i][j].secondary_all == k || j == k) a[i][j].secondary_all = zz[i];
                    if (WARP) __syncwarp();
                    if (lane == 0) a[i][zz[i]].secondary_all = -1;
                    if (WARP) __syncwarp();
                }
            }
            for (int i = 0; i < 2; ++i) {
                int* rec_of = z;
                int* cnt = z + na[i];
                // records: h[i], then g[i] (an ALT hit) when there is one
                const Reg* ph = &a[i][zz[i]];
                int fl = (0x40 << i) | extra_flag | (ph->secondary >= 0 ? 0x100 : 0);
                int hsub = ph->sub > ph->csub ? ph->sub : ph->csub;
                job_from(jb[i][nj[i]++], *ph, (int)rd[i], 0, 0, fl, q_se[i], hsub);
                nr[i] = 1;
                if (WARP) __syncwarp();
                for (int k = lane; k < na[i]; k += WARP ? 32 : 1) rec_of[k] = -1;
                if (WARP) __syncwarp();
                if (lane == 0) rec_of[zz[i]] = 0;
                if (n_pri[i] < na[i]) {
                    const Reg* pg = &a[i][n_pri[i]];
                    if (!(pg->score < c.oo.T || pg->secondary >= 0 || !pg->is_alt)) {
                        int mg = pg->secondary < 0 ? approx_mapq_se(c.o, c.oo, *pg) : 0;
                        job_from(jb[i][nj[i]++], *pg, (int)rd[i], 0, 1, 0x800 | (0x40 << i) | extra_flag, mg,
                                 pg->sub > pg->csub ? pg->sub : pg->csub);
                        if (WARP) __syncwarp();
                        if (lane == 0) rec_of[n_pri[i]] = 1;
                        nr[i] = 2;
                    }
                }
                // mem_gen_alt for the records
                if (!(c.oo.flag & MEM_F_ALL) && WARP) {  // counts by atomics, XA entries in order by ballots
                    int tot = 0;
                    for (int k = lane; k < na[i]; k += 32) cnt[k] = 0;
                    __syncwarp();
                    for (int k = lane; k < na[i]; k += 32) {
                        int rr = get_pri_idx(c.oo.XA_drop_ratio, a[i], k);
                        if (rr >= 0) {
                            atomicAdd(&cnt[rr], 1);
                            ++tot;
                            if (a[i][k].is_alt) atomicOr(&cnt[rr], 1 << 30);
                        }
                    }
                    tot = __reduce_add_sync(0xffffffffu, tot);
                    __syncwarp();
                    for (int k0 = 0; tot && k0 < na[i]; k0 += 32) {
                        int k = k0 + lane, rr = k < na[i] ? get_pri_idx(c.oo.XA_drop_ratio, a[i], k) : -1;
                        bool keep = rr >= 0 && rec_of[rr] >= 0;
                        if (keep) {
                            int cn = cnt[rr] & ((1 << 30) - 1), has_alt = cnt[rr] >> 30;
                            keep = !(cn > c.oo.max_XA_hits_alt || (!has_alt && cn > c.oo.max_XA_hits));
                        }
                        unsigned bal = __ballot_sync(0xffffffffu, keep);
                        if (keep)
                            job_from(jb[i][nj[i] + __popc(bal & ((1u << lane) - 1))], a[i][k], (int)rd[i], 1,
                                     rec_of[rr], 0, 0, a[i][k].sub > a[i][k].csub ? a[i][k].sub : a[i][k].csub);
                        nj[i] += __popc(bal);
                    }
                    __syncwarp();
                } else if (!(c.oo.flag & MEM_F_ALL)) {
                    int tot = 0;
                    for (int k = 0; k < na[i]; ++k) cnt[k] = 0;
                    for (int k = 0; k < na[i]; ++k) {
                        int rr = get_pri_idx(c.oo.XA_drop_ratio, a[i], k);
                        if (rr >= 0) { ++cnt[rr]; ++tot; if (a[i][k].is_alt) cnt[rr] |= 1 << 30; }
                    }
                    if (tot)
                        for (int k = 0; k < na[i]; ++k) {
                            int rr = get_pri_idx(c.oo.XA_drop_ratio, a[i], k);
                            if (rr < 0 || rec_of[rr] < 0) continue;
                            int cn = cnt[rr] & ((1 << 30) - 1), has_alt = cnt[rr] >> 30;
                            if (cn > c.oo.max_XA_hits_alt || (!has_alt && cn > c.oo.max_XA_hits)) continue;
                            job_from(jb[i][nj[i]++], a[i][k], (int)rd[i], 1, rec_of[rr], 0, 0,
                                     a[i][k].sub > a[i][k].csub ? a[i][k].sub : a[i][k].csub);
                        }
                }
                mate_job(jb[i][nj[i]++], ph, (int)rd[i], q_se[i], (0x40 << i) | extra_flag);
            }
        } else {  // no_pairing
            const Reg* hp[2];
            int hm[2];
            for (int i = 0; i < 2; ++i) {
                int which = -1;
                if (na[i]) {
                    if (a[i][0].score >= c.oo.T) which = 0;
                    else if (n_pri[i] < na[i] && a[i][n_pri[i]].score >= c.oo.T) which = n_pri[i];
                }
                hp[i] = which >= 0 ? &a[i][which] : 0;
                hm[i] = hp[i] && hp[i]->secondary < 0 ? approx_mapq_se(c.o, c.oo, *hp[i]) : 0;
            }
            if (!(c.flag & MEM_F_NOPAIRING) && hp[0] && hp[1] && hp[0]->rid == hp[1]->rid) {
                long long dist;
                int d = infer_dir(l_pac, a[0][0].rb, a[1][0].rb, &dist);
                if (!pes[d].failed && dist >= pes[d].low && dist <= pes[d].high) extra_flag |= 2;
            }
            for (int i = 0; i < 2; ++i) {
                nj[i] = reg2sam_jobs(c.o, c.oo, a[i], na[i], (int)rd[i], (0x40 << i) | 1 | extra_flag, jb[i],
                                     &nr[i], z, z + na[i]);
                mate_job(jb[i][nj[i]++], hp[i], (int)rd[i], hm[i], 0);
            }
        }
        for (int i = 0; i < 2; ++i) { n_jobs[rd[i]] = nj[i]; n_rec[rd[i]] = nr[i]; }
    }
}

// pe_pair_one, one thread per pair (pairs plist[t])
extern "C" __global__ void pe_pair(int n_pairs, long long first_pair, const long long* rstart, const int* n_reg,
                                   Reg* regs, const Pes* pes_all, const int* pair_batch, long long l_pac,
                                   const long long* ctg_off, const signed char* mat, const int* iopt, const int* ioo,
                                   const float* foo, double coef_fac, const int* ipe, unsigned char* scratch,
                                   const long long* sstart, const long long* jroom, Job* jobs, int* n_jobs,
                                   int* n_rec, const unsigned char* sorted, const int* plist) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_pairs) return;
    pe_pair_one<false>(plist[t], n_pairs, first_pair, rstart, n_reg, regs, pes_all, pair_batch, l_pac, ctg_off,
                       mat, iopt, ioo, foo, coef_fac, ipe, scratch, sstart, jroom, jobs, n_jobs, n_rec, sorted);
}

// pe_pair_one, one warp per pair (pairs plist[w]): for the pairs with many hits
extern "C" __global__ void pe_pair_warp(int n_pairs, long long first_pair, const long long* rstart, const int* n_reg,
                                   Reg* regs, const Pes* pes_all, const int* pair_batch, long long l_pac,
                                   const long long* ctg_off, const signed char* mat, const int* iopt, const int* ioo,
                                   const float* foo, double coef_fac, const int* ipe, unsigned char* scratch,
                                   const long long* sstart, const long long* jroom, Job* jobs, int* n_jobs,
                                   int* n_rec, const unsigned char* sorted, const int* plist) {
    long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= n_pairs) return;
    pe_pair_one<true>(plist[w], n_pairs, first_pair, rstart, n_reg, regs, pes_all, pair_batch, l_pac, ctg_off,
                       mat, iopt, ioo, foo, coef_fac, ipe, scratch, sstart, jroom, jobs, n_jobs, n_rec, sorted);
}
"""


@cache
def module(max_len: int, wide: bool = False):
    """The kernels compiled for reads up to ``max_len`` bases.

    wide: for an index kept in bwa's layout, 64-bit occurrence counts and SA values (see :class:`cubwa.index.BwaIndex`).
    """
    import cupy as cp

    extra = ("-DCUBWA_STATS",) if os.environ.get("CUBWA_STATS") else ()
    if wide:
        extra += ("-DCUBWA_WIDE_INDEX",)
    return cp.RawModule(code=SOURCE, options=("-std=c++14", f"-DMAX_LEN={max_len}", *extra))


@cache
def device_limits() -> tuple[int, int, int]:
    """Of the current GPU: its SMs, the shared memory of an SM, and the most a block can take (opt-in)."""
    import cupy as cp

    a = cp.cuda.Device().attributes
    return a["MultiProcessorCount"], a["MaxSharedMemoryPerMultiprocessor"], a["MaxSharedMemoryPerBlockOptin"]


def kernel(name: str, max_len: int, wide: bool = False):
    return module(max_len, wide).get_function(name)


def len_bucket(n: int) -> int:
    """Round a read length up, so few lengths need their own build."""
    return max(64, -(-n // 64) * 64)
