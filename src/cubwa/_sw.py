"""ksw_align2 of bwa (ksw_u8, striped SSE2 Smith-Waterman) with one thread per alignment.

bwa's mate rescue aligns the mate to a window of the reference with
``ksw_align2``. Its result depends on the SSE layout: E is opened from H
before the lazy-F loop corrects it, so only gaps within a lane's segments
count. Each thread replays the 16 byte lanes of ``ksw_u8`` exactly. The
lazy-F loop runs in closed form (a scan over the lanes, then one pass), to
the same H.

The H and E rows are kept as bytes, four lanes per register. Arithmetic runs
on half-precision pairs (``f16x2``, native on sm_80): a value x of 0 to 255
is the half 1024 + x, whose bit pattern is ``0x6400 | x``, so one byte
permute turns two bytes into a pair of halves and back, and every sum stays
exact. Scores are halves whose low byte is zero (integers of magnitude up to
8), looked up by a byte permute from the query codes. Padding cells score 0,
as in ``ksw_qinit``.

A job the thread cannot replay is flagged in ``status`` for the warp code of
``_kernels``: 2 when the query needs 16-bit scores (or more segments than
compiled), 1 when the rows above ``minsc`` overflow the local list.
"""

from __future__ import annotations

from functools import cache

import numpy as np

SW_JOB_DTYPE = np.dtype(
    [("rb", "<i8"), ("re", "<i8"), ("read", "<i4"), ("pair", "<i4"), ("key", "<i4"), ("pad", "<i4")], align=True
)
SW_OUT_DTYPE = np.dtype([(f, "<i4") for f in ("score", "te", "qe", "score2", "te2", "tb", "qb", "status")])
assert SW_JOB_DTYPE.itemsize == 32 and SW_OUT_DTYPE.itemsize == 32
B_CAP = 128  # rows above minsc kept per job (bwa's b array); more go to the warp code

SOURCE = r"""
#ifndef NSEG
#define NSEG 16
#endif
#define B_CAP @B_CAP@
#define H1024 0x64006400u
#define C64 0x64646464u

struct SwJob { long long rb, re; int read, pair, key, pad; };
struct SwOut { int score, te, qe, score2, te2, tb, qb, status; };

__device__ __forceinline__ unsigned hadd(unsigned a, unsigned b) {
    unsigned d; asm("add.rn.f16x2 %0,%1,%2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ unsigned hmax(unsigned a, unsigned b) {
    unsigned d; asm("max.f16x2 %0,%1,%2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned s) { return __byte_perm(a, b, s); }
// lanes 2m, 2m+1 of a word of 4 byte lanes, as halves 1024 + x
#define LO2(x) prmt((x), C64, 0x4140)
#define HI2(x) prmt((x), C64, 0x4342)
#define PACK(a, b) prmt((a), (b), 0x6420)

__device__ __forceinline__ int get_pac(const unsigned char* pac, long long l) {
    return (pac[l >> 2] >> ((~l & 3) << 1)) & 3;
}
__device__ __forceinline__ int ref_base(const unsigned char* pac, long long l_pac, long long pos) {
    return pos < l_pac ? get_pac(pac, pos) : 3 - get_pac(pac, (l_pac << 1) - 1 - pos);
}

struct Pass { int score, te, qe, n_b; };

// One ksw_u8 pass. Query cell k < qlen is the mate base p = q0 + qdir * k (reverse-complemented when is_rev);
// target row i is the reference base rb + (i < trev ? t0 - i : i). hc: halves -e_ins, -(o_ins + e_ins), -e_del,
// -(o_del + e_del), each as a pair. lut: per target base, the score bytes of the query codes (6: padding).
__device__ Pass ksw_u8_pass(int qlen, const unsigned char* ms, int l_ms, int is_rev, int q0, int qdir,
                            const unsigned char* pac, long long l_pac, long long rb, int tlen, int t0, int trev,
                            const unsigned* lut, const unsigned* hc, int shift, int minsc, int endsc,
                            unsigned* bent) {
    const unsigned NEI = hc[0], NOEI = hc[1], NED = hc[2], NOED = hc[3];
    int slen = (qlen + 15) >> 4;
    unsigned DSEG = 0;  // - slen e_ins, a half pair
    for (int k = 0; k < slen; ++k) DSEG = hadd(DSEG, NEI);
    unsigned QS[NSEG][4], H[NSEG][4], E[NSEG][4];
#pragma unroll
    for (int j = 0; j < NSEG; ++j)
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            unsigned s = 0;
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                int k = j + (4 * w + x) * slen, c = 6;
                if (j < slen && k < qlen) {
                    int p = q0 + qdir * k;
                    c = is_rev ? (ms[l_ms - 1 - p] < 4 ? 3 - ms[l_ms - 1 - p] : 4) : ms[p];
                }
                s |= (unsigned)(7 | c << 4) << (8 * x);  // nibbles (zero byte, code) per lane
            }
            QS[j][w] = s;  // two lanes per 16-bit selector: lanes 4w, 4w+1 low, 4w+2, 4w+3 high
            H[j][w] = E[j][w] = 0;
        }
    Pass r;
    r.score = 0; r.te = -1; r.qe = 0; r.n_b = 0;
    int gmax = 0, last_v = 0, last_i = -2;
    for (int i = 0; i < tlen; ++i) {
        int tb = ref_base(pac, l_pac, rb + (i < trev ? t0 - i : i));
        unsigned lut_lo = lut[2 * tb], lut_hi = lut[2 * tb + 1];
        unsigned h[8], f[8], mx[8];
        {
            unsigned last[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) last[w] = H[0][w];
#pragma unroll
            for (int j = 1; j < NSEG; ++j)
                if (j == slen - 1)
#pragma unroll
                    for (int w = 0; w < 4; ++w) last[w] = H[j][w];
            unsigned hl[8];
#pragma unroll
            for (int w = 0; w < 4; ++w) { hl[2 * w] = LO2(last[w]); hl[2 * w + 1] = HI2(last[w]); }
            h[0] = prmt(H1024, hl[0], 0x5432);  // _mm_slli_si128(., 1): lane L takes lane L - 1, lane 0 zero
#pragma unroll
            for (int m = 1; m < 8; ++m) h[m] = prmt(hl[m - 1], hl[m], 0x5432);
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) { f[m] = H1024; mx[m] = H1024; }
#pragma unroll
        for (int j = 0; j < NSEG; ++j) {
            if (j < slen) {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    unsigned hn[2], en[2];
#pragma unroll
                    for (int x = 0; x < 2; ++x) {
                        int m = 2 * w + x;
                        unsigned s = prmt(lut_lo, lut_hi, x ? QS[j][w] >> 16 : QS[j][w]);
                        unsigned e = x ? HI2(E[j][w]) : LO2(E[j][w]);
                        unsigned hold = x ? HI2(H[j][w]) : LO2(H[j][w]);
                        // adds(h, S) then subs(shift), saturated at 0 by e (E is never below 0)
                        unsigned v = hmax(hadd(h[m], s), e);
                        v = hmax(v, f[m]);
                        mx[m] = hmax(mx[m], v);
                        hn[x] = v;
#ifdef SAME_GAP  // o_del + e_del == o_ins + e_ins
                        unsigned vo = hadd(v, NOED);
                        en[x] = hmax(hmax(hadd(e, NED), vo), H1024);
                        f[m] = hmax(hadd(f[m], NEI), vo);
#else
                        en[x] = hmax(hmax(hadd(e, NED), hadd(v, NOED)), H1024);
                        f[m] = hmax(hadd(f[m], NEI), hadd(v, NOEI));
#endif
                        h[m] = hold;
                    }
                    H[j][w] = PACK(hn[0], hn[1]);
                    E[j][w] = PACK(en[0], en[1]);
                }
            }
        }
        // the lazy-F loop in closed form. That loop only lowers f (by e_ins a segment) and raises H to it, and stops
        // where no f can raise H any more, so H(j, L) ends as max(H, Fin(L) - j e_ins), where Fin(L), the f entering
        // lane L, is max(fout(L - 1), Fin(L - 1) - slen e_ins), fout being f after the main loop: a scan over the 16
        // lanes, by doubling. f is not saturated at 0 (a value below acts as 0, as in the loop)
        {
            unsigned fi[8], t[8];
            fi[0] = prmt(H1024, f[0], 0x5432);  // shifted by one lane, lane 0 zero
#pragma unroll
            for (int m = 1; m < 8; ++m) fi[m] = prmt(f[m - 1], f[m], 0x5432);
            unsigned D = DSEG;  // - slen e_ins, then doubled
            t[0] = prmt(H1024, fi[0], 0x5432);
#pragma unroll
            for (int m = 1; m < 8; ++m) t[m] = prmt(fi[m - 1], fi[m], 0x5432);
#pragma unroll
            for (int m = 0; m < 8; ++m) fi[m] = hmax(fi[m], hadd(t[m], D));
#pragma unroll
            for (int sh = 1; sh < 8; sh <<= 1) {  // shifts of 2, 4 and 8 lanes: whole half pairs
                D = hadd(D, D);
#pragma unroll
                for (int m = 0; m < 8; ++m) t[m] = m >= sh ? fi[m - sh] : H1024;
#pragma unroll
                for (int m = 0; m < 8; ++m) fi[m] = hmax(fi[m], hadd(t[m], D));
            }
#pragma unroll
            for (int j = 0; j < NSEG; ++j) {
                if (j < slen) {
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        unsigned a0 = hmax(LO2(H[j][w]), fi[2 * w]), a1 = hmax(HI2(H[j][w]), fi[2 * w + 1]);
                        H[j][w] = PACK(a0, a1);
                        fi[2 * w] = hadd(fi[2 * w], NEI);
                        fi[2 * w + 1] = hadd(fi[2 * w + 1], NEI);
                    }
                }
            }
        }
        unsigned v = hmax(hmax(hmax(mx[0], mx[1]), hmax(mx[2], mx[3])), hmax(hmax(mx[4], mx[5]), hmax(mx[6], mx[7])));
        int lo = v & 0xffff, hi = v >> 16;
        int imax = (lo > hi ? lo : hi) - 0x6400;
        if (imax >= minsc) {  // the b array of ksw.c
            if (r.n_b == 0 || last_i + 1 != i) {
                if (r.n_b < B_CAP) bent[r.n_b] = (unsigned)imax << 24 | (unsigned)i;
                ++r.n_b; last_v = imax; last_i = i;
            } else if (last_v < imax) {
                if (r.n_b <= B_CAP) bent[r.n_b - 1] = (unsigned)imax << 24 | (unsigned)i;
                last_v = imax; last_i = i;
            }
        }
        if (imax > gmax) {
            gmax = imax; r.te = i;
            // qe: the smallest query cell of this row holding the maximum (Hmax of ksw.c)
            unsigned rep = (unsigned)imax * 0x01010101u;
            int best = 1 << 30;
#pragma unroll
            for (int j = 0; j < NSEG; ++j) {
                if (j < slen) {
                    unsigned m16 = 0;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        unsigned bits = __vcmpeq4(H[j][w], rep) >> 7 & 0x01010101u;
                        m16 |= (bits * 0x01020408u) >> 24 << (4 * w);
                    }
                    if (m16) {
                        int k = j + (__ffs(m16) - 1) * slen;
                        best = k < best ? k : best;
                    }
                }
            }
            r.qe = best;
            if (gmax + shift >= 255 || gmax >= endsc) break;
        }
    }
    r.score = gmax + shift < 255 ? gmax : 255;
    return r;
}

// ksw_align2 with the flags of mem_matesw (KSW_XSUBO | KSW_XSTART | KSW_XBYTE, minsc), one thread per job: the
// mate (reverse-complemented for orientations 1 and 2) against the reference [rb, re).
extern "C" __global__ void sw_u8_jobs(int n, const SwJob* jobs, const unsigned char* seqs, const long long* off,
                                      const int* lens, const unsigned char* pac, long long l_pac,
                                      const unsigned* lut, const unsigned* hc, int shift, int mx_mat, int a,
                                      int minsc, SwOut* out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    SwJob jb = jobs[t];
    int r_or = jb.key & 3, is_rev = (r_or >> 1) != (r_or & 1);
    int l_ms = lens[jb.read];
    const unsigned char* ms = seqs + off[jb.read];
    int tlen = (int)(jb.re - jb.rb);
    SwOut o;
    o.score = 0; o.te = o.qe = o.score2 = o.te2 = o.tb = o.qb = -1; o.status = 0;
    if (l_ms * a >= 250 || ((l_ms + 15) >> 4) > NSEG) { o.status = 2; out[t] = o; return; }
    unsigned bent[B_CAP];
    Pass f = ksw_u8_pass(l_ms, ms, l_ms, is_rev, 0, 1, pac, l_pac, jb.rb, tlen, 0, 0, lut, hc, shift, minsc,
                         0x10000, bent);
    if (f.n_b > B_CAP) { o.status = 1; out[t] = o; return; }
    o.score = f.score; o.te = f.te;
    if (f.score != 255) {
        o.qe = f.qe;
        if (f.n_b) {
            int w = (f.score + mx_mat - 1) / mx_mat, low = f.te - w, high = f.te + w;
            for (int i = 0; i < f.n_b; ++i) {
                int e = (int)(bent[i] & 0xffffffu), v = (int)(bent[i] >> 24);
                if ((e < low || e > high) && v > o.score2) { o.score2 = v; o.te2 = e; }
            }
        }
    }
    if (f.score >= minsc) {  // the start: the reversed query [0, qe] against the target reversed up to te
        Pass b = ksw_u8_pass(o.qe + 1, ms, l_ms, is_rev, o.qe, -1, pac, l_pac, jb.rb, tlen, o.te, o.te + 1, lut, hc,
                             shift, 0x10000, f.score, bent);
        if (b.score == f.score) { o.tb = o.te - b.te; o.qb = o.qe - b.qe; }
    }
    out[t] = o;
}
""".replace("@B_CAP@", str(B_CAP))


@cache
def module(nseg: int, same_gap: bool = False):
    import cupy as cp

    extra = ("-DSAME_GAP",) if same_gap else ()
    return cp.RawModule(code=SOURCE, options=("-std=c++14", f"-DNSEG={nseg}", *extra))


def threads_for(nseg: int) -> int:
    """Threads per block of sw_u8_jobs: jobs differ in length, and a small block waits less for its longest."""
    return 32 if nseg <= 10 else 256


def nseg_for(max_len: int) -> int:
    """Segments compiled for queries up to max_len: a multiple of 2, at least 2, at most 16."""
    return min(16, max(2, -(-((max_len + 15) // 16) // 2) * 2))


def score_tables(mat: np.ndarray, o_del: int, e_del: int, o_ins: int, e_ins: int):
    """The constants of sw_u8_jobs: score bytes per target base, gap halves, shift and max of the matrix.

    Returns None when a score is not a half with a zero low byte (an integer of magnitude above 8, or odd above
    8): the warp code then aligns every job.
    """
    mat = np.asarray(mat, dtype=np.int64)
    lut = np.zeros((4, 8), np.uint8)
    for tb in range(4):
        for c in range(6):
            v = mat[tb * 5 + c]  # c = 5 ('-') reads the next row, as ksw_qinit does
            h = np.array([v], np.float16).view(np.uint16)[0]
            if float(np.float16(v)) != v or h & 0xFF:
                return None
            lut[tb, c] = h >> 8
    hc = np.array([[-e_ins] * 2, [-(o_ins + e_ins)] * 2, [-e_del] * 2, [-(o_del + e_del)] * 2], np.float16)
    if (hc.astype(np.int64) != np.array([-e_ins, -(o_ins + e_ins), -e_del, -(o_del + e_del)])[:, None]).any():
        return None
    shift = (256 - (int(mat.min()) & 0xFF)) & 0xFF
    return lut.view(np.uint32).reshape(-1), hc.view(np.uint32).reshape(-1), shift, int(max(0, mat.max()))
