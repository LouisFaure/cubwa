"""Per-cell (and bulk) allele counts at known VCF sites while aligning, matching ``cellsnp-lite`` 1.2.3.

Counts alleles directly from ``cubwa``'s aligned reads on the GPU without
writing or sorting a BAM file. Writes the exact files of ``cellsnp-lite``
(mode 1a with cell barcodes, or single-sample bulk mode without):
``cellSNP.base.vcf``, ``cellSNP.samples.tsv``, and ``cellSNP.tag.{AD,DP,OTH}.mtx``.

Because DNA / scATAC libraries have no UMIs, primary alignments are
deduplicated per ``(site, barcode, pair_key)`` using ``samtools markdup``'s
exact pair coordinates, orientation, base-quality score (``sum(q >= 15)``), and
read-name tie-break rules — matching ``cubam markdup`` followed by
``cubam cellsnp --umi-tag None``.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .barcodes import BarcodeMatcher, BatchBarcodes, decode_barcodes, resolve_multi
from .index import BwaIndex

THREADS = 256
MIN_MARKDUP_Q = 15
SITE_SLICE_ROWS = 4_000_000
ROWS_TEXT_CHUNK = 1 << 23  # MatrixMarket rows formatted per GPU chunk

# samtools markdup orientation codes (matching cubam.apps.markdup)
_O_FF, _O_RR, _O_FR, _O_RF = 2, 3, 5, 7

_BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}

_SOURCE = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

struct Job {
    long long rb, re;
    int qb, qe, rid, truesc, w, score, sub, alt_sc, is_alt, flag, mapq, read, kind, rec;
};

__device__ __forceinline__ int lower_bound_u64(const u64* a, int n, u64 key) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (a[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ void cigar_metrics(const u32* cg, int n_cigar, int& rlen, int& aln_len,
                                              int& lclip, int& rclip) {
    rlen = 0; aln_len = 0; lclip = 0; rclip = 0;
    if (n_cigar <= 0) return;
    int seen = 0;
    for (int k = 0; k < n_cigar; ++k) {
        u32 v = cg[k];
        int op = (int)(v & 0xf);
        int len = (int)(v >> 4);
        bool clip = (op == 3 || op == 4);
        if (!seen) {
            if (clip) { lclip += len; continue; }
            seen = 1;
        }
        if (op == 0) { rlen += len; aln_len += len; }
        else if (op == 2) rlen += len;
    }
    for (int k = n_cigar - 1; k >= 0; --k) {
        u32 v = cg[k];
        int op = (int)(v & 0xf);
        if (op == 3 || op == 4) rclip += (int)(v >> 4);
        else break;
    }
}

// Base (0..3 for ACGT, 4 for N, 7 if deletion / uncovered) of alignment at 0-based ref coordinate target_pos.
__device__ __forceinline__ int base_at_pos(const u32* cg, int n_cigar, long long pos, int rev,
                                           const u8* seq, int l_seq, long long target_pos) {
    long long rpos = pos;
    int qpos = 0;
    for (int k = 0; k < n_cigar; ++k) {
        u32 v = cg[k];
        int op = (int)(v & 0xf);
        int len = (int)(v >> 4);
        if (op == 0) {
            if (target_pos >= rpos && target_pos < rpos + len) {
                int qi = qpos + (int)(target_pos - rpos);
                int c = rev ? (int)seq[l_seq - 1 - qi] : (int)seq[qi];
                c = c > 4 ? 4 : c;
                if (rev && c < 4) c = 3 - c;
                return c;
            }
            rpos += len;
            qpos += len;
        } else if (op == 1 || op == 3) {
            qpos += len;
        } else if (op == 2) {
            if (target_pos >= rpos && target_pos < rpos + len) return 7;
            rpos += len;
        }
    }
    return 7;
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

// Compute canonical samtools markdup pair key for two mapped primary mates (0: read1, 1: read2).
// Packed into two uint64 values (pk0, pk1) with zero collisions for BAM-range coordinates:
//   pk0 = (u64(u32(left_coord)) << 32) | u64(u32(right_coord))
//   pk1 = (u64(u32(left_tid)) << 36) | (u64(u32(right_tid)) << 4) | u64(orient_code)
// orient_code: 0=FF, 1=RR, 2=FR, 3=RF; single-end uses bit 3 set (8=single_F, 9=single_R).
__device__ __forceinline__ void make_pair_key(int tid0, long long pos0, int rev0, int rlen0, int lc0, int rc0,
                                              int tid1, long long pos1, int rev1, int rlen1, int lc1, int rc1,
                                              u64& pk0, u64& pk1) {
    long long c0 = pos0 - lc0 + 1;
    long long e0 = pos0 + (rlen0 > 1 ? rlen0 : 1) + rc0;
    long long c1 = pos1 - lc1 + 1;
    long long e1 = pos1 + (rlen1 > 1 ? rlen1 : 1) + rc1;
    bool same = (rev0 == rev1);
    bool lm0;
    if (tid0 != tid1) lm0 = tid0 < tid1;
    else if (same) lm0 = !rev0 ? (c0 <= c1) : (e0 <= e1);
    else lm0 = rev0 ? (e0 <= c1) : (c0 <= e1);

    int ltid, rtid, orient;
    long long lcoord, rcoord;
    if (lm0) {
        ltid = tid0; rtid = tid1;
        if (same) {
            lcoord = c0; rcoord = e1;
            orient = !rev0 ? 0 : 1;  // read1 is leftmost: O_FF if fwd else O_RR
        } else {
            lcoord = rev0 ? e0 : c0;
            rcoord = rev0 ? c1 : e1;
            orient = !rev0 ? 2 : 3;  // O_FR if fwd else O_RF
        }
    } else {
        ltid = tid1; rtid = tid0;
        if (same) {
            lcoord = c1; rcoord = e0;
            orient = !rev1 ? 1 : 0;  // read2 is leftmost: O_RR if fwd else O_FF (matches samtools r1 check)
        } else {
            lcoord = rev1 ? e1 : c1;
            rcoord = rev1 ? c0 : e0;
            orient = !rev1 ? 2 : 3;  // O_FR if fwd else O_RF
        }
    }
    pk0 = ((u64)(u32)lcoord << 32) | (u64)(u32)rcoord;
    pk1 = ((u64)(u32)ltid << 36) | ((u64)(u32)rtid << 4) | (u64)orient;
}

__device__ __forceinline__ void make_single_key(int tid, long long pos, int rev, int rlen, int lc, int rc,
                                                u64& pk0, u64& pk1) {
    long long coord = rev ? (pos + (rlen > 1 ? rlen : 1) + rc) : (pos - lc + 1);
    pk0 = (u64)(u32)coord;
    pk1 = ((u64)(u32)tid << 36) | (u64)(rev ? 9 : 8);
}

// Extract SNP hits for n_units (pairs when paired == 1, reads when paired == 0).
// Two-pass kernel: when out_site == 0, writes hit count per unit to nhit[u]; otherwise fills arrays from hoff[u].
// Primary hits (kind_dedup == 1) carry packed bases (base_r1 | (base_r2 << 4), 7 = uncovered/filtered) and exact
// samtools markdup pair key + score + read name words so duplicates compete identically across batches.
// Supplementary hits (kind_dedup == 0, which > 0) are never marked duplicate by samtools/cubam markdup.
extern "C" __global__ void extract_snp_hits(
    int paired, int n_units, int dedup, int no_orphan, int min_mapq, int min_len, int min_q,
    const long long* jstart, const int* n_rec, const Job* jobs,
    const int* a_rid, const long long* a_pos, const int* a_rev, const int* a_ncig,
    const long long* cig_start, const u32* cigars,
    const u8* seqs, const u8* quals, const long long* seq_off, const int* seq_len,
    const u8* names, const long long* name_off, const int* name_len,
    const int* bc_match,  // null in bulk mode
    const u64* site_key, int n_sites,
    u32* nhit, const long long* hoff,
    u32* out_site, u8* out_bases, u8* out_dedup, u64* out_pk0, u64* out_pk1, int* out_score,
    u64* out_w0, u64* out_w1, u64* out_w2, u64* out_w3) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n_units) return;
    if (bc_match && bc_match[u] < 0) {
        if (!out_site) nhit[u] = 0;
        return;
    }

    int r0 = paired ? (2 * u) : u;
    int r1 = paired ? (2 * u + 1) : -1;
    long long t0 = jstart[r0];
    long long t1 = paired ? jstart[r1] : -1;

    // Primary records of mate 0 (and mate 1 when paired)
    const Job& j0 = jobs[t0];
    int rid0 = a_rid[t0], nc0 = rid0 >= 0 ? a_ncig[t0] : 0;
    bool ok_prim0 = (rid0 >= 0) && ((j0.flag & 0xb00) == 0);
    int rlen0 = 0, aln0 = 0, lc0 = 0, rc0 = 0;
    if (ok_prim0) cigar_metrics(cigars + cig_start[t0], nc0, rlen0, aln0, lc0, rc0);
    bool pass0 = ok_prim0 && (j0.mapq >= min_mapq) && (aln0 >= min_len) && (!no_orphan || !paired || (j0.flag & 2));

    bool ok_prim1 = false, pass1 = false;
    int rid1 = -1, nc1 = 0, rlen1 = 0, aln1 = 0, lc1 = 0, rc1 = 0;
    long long pos1 = -1;
    int rev1 = 0;
    if (paired) {
        const Job& j1 = jobs[t1];
        rid1 = a_rid[t1];
        nc1 = rid1 >= 0 ? a_ncig[t1] : 0;
        ok_prim1 = (rid1 >= 0) && ((j1.flag & 0xb00) == 0);
        if (ok_prim1) {
            pos1 = a_pos[t1];
            rev1 = a_rev[t1];
            cigar_metrics(cigars + cig_start[t1], nc1, rlen1, aln1, lc1, rc1);
        }
        pass1 = ok_prim1 && (j1.mapq >= min_mapq) && (aln1 >= min_len) && (!no_orphan || (j1.flag & 2));
    }

    long long pos0 = ok_prim0 ? a_pos[t0] : -1;
    int rev0 = ok_prim0 ? a_rev[t0] : 0;

    // Site index ranges covered by primary mate 0 and mate 1
    int s0_lo = 0, s0_hi = 0, s1_lo = 0, s1_hi = 0;
    bool scan0 = dedup ? ok_prim0 : pass0;
    bool scan1 = dedup ? ok_prim1 : pass1;
    if (scan0 && rlen0 > 0) {
        u64 lo_k = ((u64)(u32)rid0 << 32) | (u64)(u32)pos0;
        u64 hi_k = ((u64)(u32)rid0 << 32) | (u64)(u32)(pos0 + rlen0);
        s0_lo = lower_bound_u64(site_key, n_sites, lo_k);
        s0_hi = lower_bound_u64(site_key, n_sites, hi_k);
    }
    if (scan1 && rlen1 > 0) {
        u64 lo_k = ((u64)(u32)rid1 << 32) | (u64)(u32)pos1;
        u64 hi_k = ((u64)(u32)rid1 << 32) | (u64)(u32)(pos1 + rlen1);
        s1_lo = lower_bound_u64(site_key, n_sites, lo_k);
        s1_hi = lower_bound_u64(site_key, n_sites, hi_k);
    }

    long long dst = out_site ? hoff[u] : 0;
    u32 count = 0;

    // Precompute markdup metadata once if any primary site hit exists
    u64 pk0 = 0, pk1 = 0;
    int score = 0;
    u64 nw[4] = {0, 0, 0, 0};
    if (out_site && dedup && (s0_lo < s0_hi || s1_lo < s1_hi)) {
        if (paired && ok_prim0 && ok_prim1) {
            make_pair_key(rid0, pos0, rev0, rlen0, lc0, rc0, rid1, pos1, rev1, rlen1, lc1, rc1, pk0, pk1);
            score = read_qual_score(quals, seq_off[r0], seq_len[r0], min_q)
                  + read_qual_score(quals, seq_off[r1], seq_len[r1], min_q);
        } else if (ok_prim0) {
            make_single_key(rid0, pos0, rev0, rlen0, lc0, rc0, pk0, pk1);
            score = read_qual_score(quals, seq_off[r0], seq_len[r0], min_q);
        } else {
            make_single_key(rid1, pos1, rev1, rlen1, lc1, rc1, pk0, pk1);
            score = read_qual_score(quals, seq_off[r1], seq_len[r1], min_q);
        }
        pack_name32(names, name_off[r0], name_len[r0], nw);
    }

    // Merge the two sorted site index ranges [s0_lo, s0_hi) and [s1_lo, s1_hi) -> one row per distinct site
    int i0 = s0_lo, i1 = s1_lo;
    while (i0 < s0_hi || i1 < s1_hi) {
        int s;
        bool has0 = false, has1 = false;
        if (i0 < s0_hi && (i1 >= s1_hi || i0 < i1)) {
            s = i0++; has0 = true;
        } else if (i1 < s1_hi && (i0 >= s0_hi || i1 < i0)) {
            s = i1++; has1 = true;
        } else {
            s = i0++; i1++; has0 = true; has1 = true;
        }
        long long spos = (long long)(site_key[s] & 0xffffffffULL);
        int b0 = (has0 && pass0)
            ? base_at_pos(cigars + cig_start[t0], nc0, pos0, rev0, seqs + seq_off[r0], seq_len[r0], spos)
            : 7;
        int b1 = (has1 && pass1)
            ? base_at_pos(cigars + cig_start[t1], nc1, pos1, rev1, seqs + seq_off[r1], seq_len[r1], spos)
            : 7;
        // When not deduplicating, skip sites where neither mate actually covers with a passing base
        if (!dedup && b0 == 7 && b1 == 7) continue;
        if (out_site) {
            long long idx = dst + count;
            out_site[idx] = (u32)s;
            out_bases[idx] = (u8)(b0 | (b1 << 4));
            out_dedup[idx] = (u8)(dedup ? 1 : 0);
            if (dedup) {
                out_pk0[idx] = pk0;
                out_pk1[idx] = pk1;
                out_score[idx] = score;
                out_w0[idx] = nw[0];
                out_w1[idx] = nw[1];
                out_w2[idx] = nw[2];
                out_w3[idx] = nw[3];
            }
        }
        ++count;
    }

    // Supplementary records (which >= 1): never marked duplicate by samtools/cubam markdup
    int n_mates = paired ? 2 : 1;
    for (int m = 0; m < n_mates; ++m) {
        int r = r0 + m;
        int nr = n_rec[r];
        for (int which = 1; which < nr; ++which) {
            long long ts = jstart[r] + which;
            const Job& js = jobs[ts];
            int rids = a_rid[ts];
            if (rids < 0 || (js.flag & 0x300)) continue;  // exclude secondary (0x100) and QC-fail (0x200)
            if (js.mapq < min_mapq) continue;
            if (no_orphan && paired && !(js.flag & 2)) continue;
            int ncs = a_ncig[ts], rlens, alns, lcs, rcs;
            cigar_metrics(cigars + cig_start[ts], ncs, rlens, alns, lcs, rcs);
            if (alns < min_len || rlens <= 0) continue;
            long long poss = a_pos[ts];
            int revs = a_rev[ts];
            u64 lo_k = ((u64)(u32)rids << 32) | (u64)(u32)poss;
            u64 hi_k = ((u64)(u32)rids << 32) | (u64)(u32)(poss + rlens);
            int slo = lower_bound_u64(site_key, n_sites, lo_k);
            int shi = lower_bound_u64(site_key, n_sites, hi_k);
            for (int s = slo; s < shi; ++s) {
                long long spos = (long long)(site_key[s] & 0xffffffffULL);
                int bs = base_at_pos(cigars + cig_start[ts], ncs, poss, revs, seqs + seq_off[r], seq_len[r], spos);
                if (bs == 7) continue;
                if (out_site) {
                    long long idx = dst + count;
                    out_site[idx] = (u32)s;
                    out_bases[idx] = (u8)(bs | (7 << 4));
                    out_dedup[idx] = 0;
                }
                ++count;
            }
        }
    }

    if (!out_site) nhit[u] = count;
}

__device__ __forceinline__ int dec_len(long long v) {
    int n = 1;
    while (v >= 10) { v /= 10; ++n; }
    return n;
}

__device__ __forceinline__ long long put_dec(u8* dst, long long pos, long long v) {
    char tmp[20];
    int k = 0;
    do { tmp[k++] = (char)('0' + (v % 10)); v /= 10; } while (v);
    while (k) dst[pos++] = (u8)tmp[--k];
    return pos;
}

// Format 3-column tab-separated MatrixMarket coordinate rows on GPU.
extern "C" __global__ void format_mtx_rows(long long n, const long long* c0, const long long* c1, const long long* c2,
                                           long long* sizes, u8* out, const long long* out_off) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!out) {
        sizes[i] = dec_len(c0[i]) + 1 + dec_len(c1[i]) + 1 + dec_len(c2[i]) + 1;
        return;
    }
    long long p = out_off[i];
    p = put_dec(out, p, c0[i]);
    out[p++] = '\t';
    p = put_dec(out, p, c1[i]);
    out[p++] = '\t';
    p = put_dec(out, p, c2[i]);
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


def _open_text(path: Path):
    with open(path, "rb") as fh:
        gz = fh.read(2) == b"\x1f\x8b"
    if not gz:
        return open(path, encoding="utf-8")
    try:
        from isal import igzip

        return igzip.open(path, "rt", encoding="utf-8")
    except ImportError:
        return gzip.open(path, "rt", encoding="utf-8")


def _read_vcf_sites(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, int]:
    """Read biallelic single-base sites from a VCF (plain or gzipped), matching cellsnp-lite.

    Returns ``(chroms, pos_1based, ref_code, alt_code, n_skipped)``.
    ``ref_code`` / ``alt_code``: 0..3 for ACGT, 4 for N, -1 for missing/'.'.
    """
    path = Path(path)
    chroms: list[str] = []
    positions: list[int] = []
    refs: list[int] = []
    alts: list[int] = []
    skipped = 0
    with _open_text(path) as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\r\n").split("\t", 5)
            if len(parts) < 5:
                continue
            ref, alt = parts[3], parts[4]
            if len(ref) > 1 or "," in alt or (len(alt) > 1 and alt != "."):
                skipped += 1
                continue
            chroms.append(parts[0])
            positions.append(int(parts[1]))
            refs.append(_BASE_MAP.get(ref[:1].upper(), -1))
            alts.append(_BASE_MAP.get(alt[:1].upper(), -1))
    return (
        chroms,
        np.asarray(positions, dtype=np.int64),
        np.asarray(refs, dtype=np.int8),
        np.asarray(alts, dtype=np.int8),
        skipped,
    )


def _encode_barcode(name: str, cb_len: int, suffix: str) -> int | None:
    if suffix and name.endswith(suffix):
        name = name[: -len(suffix)]
    if len(name) != cb_len:
        return None
    v = 0
    for ch in name.upper():
        code = _BASE_MAP.get(ch, -1)
        if code < 0 or code > 3:
            return None
        v = (v << 2) | code
    return v


def _infer_allele(bc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """infer_allele of cellsnp-lite on an (n, 5) array: the two most frequent bases (ties: lower index)."""
    k1 = np.where(bc[:, 0] < bc[:, 1], 1, 0)
    k2 = 1 - k1
    m1 = np.maximum(bc[:, 0], bc[:, 1])
    m2 = np.minimum(bc[:, 0], bc[:, 1])
    for i in range(2, 5):
        c = bc[:, i]
        gt1 = c > m1
        gt2 = ~gt1 & (c > m2)
        m2, k2 = np.where(gt1, m1, np.where(gt2, c, m2)), np.where(gt1, k1, np.where(gt2, i, k2))
        m1, k1 = np.where(gt1, c, m1), np.where(gt1, i, k1)
    return k1, k2


def _infer_alt(bc: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """infer_alt of cellsnp-lite: most frequent base other than REF (first on ties)."""
    masked = bc.copy()
    masked[np.arange(bc.shape[0]), np.maximum(ref, 0)] = -1
    k = np.argmax(masked, axis=1)
    none = masked.max(axis=1) <= 0
    return np.where(none, np.where(ref == 0, 1, 0), k).astype(np.int8)


def _call_sites(bc: np.ndarray, ref: np.ndarray, alt: np.ndarray, min_count: int, min_maf: float):
    n = bc.shape[0]
    tc = bc.sum(axis=1)
    inf_ref, inf_alt = _infer_allele(bc)
    kept = (tc >= min_count) & (tc > 0) & ~(bc[np.arange(n), inf_alt] < tc * min_maf)
    no_ref = ref < 0
    ref_out = np.where(no_ref, inf_ref, ref).astype(np.int8)
    alt_out = np.where(no_ref, inf_alt, np.where(alt < 0, _infer_alt(bc, ref_out), alt)).astype(np.int8)
    return kept, ref_out, alt_out


def _dedup_primary_gpu(site, cb, bases, pk0, pk1, score, w0, w1, w2, w3):
    """Keep the highest-scoring (tie: smallest read name) pair per ``(site, cb, pk0, pk1)`` on GPU."""
    import cupy as cp

    n = int(site.size)
    if n <= 1:
        return site, cb, bases, pk0, pk1, score, w0, w1, w2, w3
    inv_score = (~score.astype(cp.uint32)).astype(cp.uint64)
    order = cp.lexsort(
        cp.stack([w3, w2, w1, w0, inv_score, pk1, pk0, cb.astype(cp.uint64), site.astype(cp.uint64)])
    )
    site, cb, bases = site[order], cb[order], bases[order]
    pk0, pk1, score = pk0[order], pk1[order], score[order]
    w0, w1, w2, w3 = w0[order], w1[order], w2[order], w3[order]
    first = cp.ones(n, dtype=cp.bool_)
    first[1:] = (site[1:] != site[:-1]) | (cb[1:] != cb[:-1]) | (pk0[1:] != pk0[:-1]) | (pk1[1:] != pk1[:-1])
    sel = cp.flatnonzero(first)
    return (
        site[sel],
        cb[sel],
        bases[sel],
        pk0[sel],
        pk1[sel],
        score[sel],
        w0[sel],
        w1[sel],
        w2[sel],
        w3[sel],
    )


def _unpack_bases_gpu(site, cb, bases):
    """Unpack packed pair bases (lo | hi << 4, 7 = empty) into individual ``(site, cb, base)`` hits."""
    import cupy as cp

    if not site.size:
        return site, cb, cp.empty(0, dtype=cp.uint8)
    b0 = bases & np.uint8(0x0F)
    b1 = (bases >> np.uint8(4)) & np.uint8(0x0F)
    k0 = cp.flatnonzero(b0 < 5)
    k1 = cp.flatnonzero(b1 < 5)
    if k0.size and k1.size:
        return (
            cp.concatenate([site[k0], site[k1]]),
            cp.concatenate([cb[k0], cb[k1]]),
            cp.concatenate([b0[k0], b1[k1]]),
        )
    if k0.size:
        return site[k0], cb[k0], b0[k0]
    if k1.size:
        return site[k1], cb[k1], b1[k1]
    return cp.empty(0, dtype=site.dtype), cp.empty(0, dtype=cb.dtype), cp.empty(0, dtype=cp.uint8)


def _format_mtx_chunk(c0, c1, c2) -> bytes:
    import cupy as cp

    n = int(c0.size)
    if n == 0:
        return b""
    g0, g1, g2 = (cp.asarray(x, dtype=cp.int64) for x in (c0, c1, c2))
    sizes = cp.empty(n, dtype=cp.int64)
    grid = ((n + THREADS - 1) // THREADS,)
    fn = _kernel("format_mtx_rows")
    fn(grid, (THREADS,), (np.int64(n), g0, g1, g2, sizes, np.uint64(0), np.uint64(0)))
    off = cp.zeros(n + 1, dtype=cp.int64)
    cp.cumsum(sizes, out=off[1:])
    buf = cp.empty(int(off[-1]), dtype=cp.uint8)
    fn(grid, (THREADS,), (np.int64(n), g0, g1, g2, sizes, buf, off))
    return buf.get().tobytes()


@dataclass
class AlleleStats:
    """Summary counts from on-the-fly ``cellsnp-lite`` allele counting."""

    sites_in: int = 0
    sites_skipped: int = 0
    sites_on_contigs: int = 0
    sites_kept: int = 0
    cells: int = 0
    raw_hits: int = 0
    barcodes: dict = field(default_factory=dict)


class AlleleCollector:
    """Collects per-cell (or bulk) allele hits across GPU batches and writes ``cellsnp-lite`` files."""

    def __init__(
        self,
        index: BwaIndex,
        sites_vcf: str | Path,
        matcher: BarcodeMatcher | None = None,
        *,
        barcodes: str | Path | list[str] | None = None,
        sample_name: str = "sample",
        min_mapq: int = 20,
        min_len: int = 30,
        min_count: int = 20,
        min_maf: float = 0.0,
        no_orphan: bool = True,
        dedup: bool = True,
    ):
        import cupy as cp

        self.index = index
        self.matcher = matcher
        self.sample_name = sample_name
        self.min_mapq = min_mapq
        self.min_len = min_len
        self.min_count = min_count
        self.min_maf = min_maf
        self.no_orphan = no_orphan
        self.dedup = dedup

        chroms, pos, ref, alt, skipped = _read_vcf_sites(sites_vcf)
        self.chroms = chroms
        self.pos = pos
        self.ref = ref
        self.alt = alt

        ctg_idx = {c.name: i for i, c in enumerate(index.contigs)}
        ctg_len = np.asarray([c.length for c in index.contigs], dtype=np.int64)
        rid_map: dict[str, int] = {}
        for c in set(chroms):
            rid_map[c] = ctg_idx.get(c, ctg_idx.get(c[3:], -1) if c.startswith("chr") else ctg_idx.get("chr" + c, -1))
        rid = np.fromiter((rid_map[c] for c in chroms), dtype=np.int64, count=len(chroms))
        found = (rid >= 0) & (pos >= 1) & (pos <= ctg_len[np.maximum(rid, 0)])
        key = np.where(found, (rid << 32) | (pos - 1), np.iinfo(np.int64).max)
        order = np.argsort(key, kind="stable")
        self.order = order[found[order]]  # sorted site index -> row in chroms/pos/ref/alt
        sorted_keys = key[self.order].astype(np.uint64)
        self.n_sites = int(sorted_keys.size)
        self.d_sites = cp.asarray(sorted_keys if self.n_sites else np.zeros(1, dtype=np.uint64))

        self.barcode_names: list[str] | None = None
        if barcodes is not None:
            if matcher is None:
                raise ValueError("--snp-barcodes requires --barcode-fastq")
            if isinstance(barcodes, list):
                names = [x.strip() for x in barcodes if x.strip()]
            else:
                with _open_text(Path(barcodes)) as fh:
                    names = [x.strip() for x in fh.read().splitlines() if x.strip()]
            if len(set(names)) != len(names):
                raise ValueError(f"--snp-barcodes {barcodes}: duplicate barcodes")
            if "-" in names:
                raise ValueError(f"--snp-barcodes {barcodes}: '-' is not a valid barcode")
            self.barcode_names = names

        self.stats = AlleleStats(
            sites_in=len(chroms) + skipped,
            sites_skipped=skipped,
            sites_on_contigs=self.n_sites,
        )

        # Primary (dedup) chunks and non-dedup (supplementary or dedup=False) chunks on host:
        #   primary exact: (site, cb_u64, bases, pk0, pk1, score, w0, w1, w2, w3)
        #   primary one  : (site, wl_idx, bases, pk0, pk1, score, w0, w1, w2, w3)
        #   primary multi: (base_tuple, mcb, mq, nm)
        #   nondedup exact/one/multi: (site, cb_or_wl, bases)
        self._p_exact: list[tuple] = []
        self._p_one: list[tuple] = []
        self._p_multi: list[tuple] = []
        self._s_exact: list[tuple] = []
        self._s_one: list[tuple] = []
        self._s_multi: list[tuple] = []

    def add(self, batch, jb, al, bm: BatchBarcodes | None, *, paired: bool) -> None:
        """Extract SNP hits from one aligned GPU group."""
        import cupy as cp

        if self.n_sites == 0:
            return
        n_units = (len(batch) // 2) if paired else len(batch)
        if n_units == 0:
            return

        nhit = cp.zeros(n_units, dtype=cp.uint32)
        grid = ((n_units + THREADS - 1) // THREADS,)
        bc_match_arg = np.uint64(0) if bm is None else bm.match
        fn = _kernel("extract_snp_hits")
        common = (
            np.int32(1 if paired else 0),
            np.int32(n_units),
            np.int32(1 if self.dedup else 0),
            np.int32(1 if self.no_orphan else 0),
            np.int32(self.min_mapq),
            np.int32(self.min_len),
            np.int32(MIN_MARKDUP_Q),
            jb.start,
            jb.n_rec,
            jb.jobs,
            al.rid,
            al.pos,
            al.rev,
            al.n_cigar,
            al.cig_start,
            al.cigars,
            batch.codes,
            batch.quals,
            batch.offsets,
            batch.lengths,
            batch.names,
            batch.name_offsets,
            batch.name_lengths,
            bc_match_arg,
            self.d_sites,
            np.int32(self.n_sites),
            nhit,
        )
        null = np.uint64(0)
        fn(grid, (THREADS,), (*common, null, null, null, null, null, null, null, null, null, null, null))
        hoff = cp.zeros(n_units + 1, dtype=cp.int64)
        cp.cumsum(nhit.astype(cp.int64), out=hoff[1:])
        total = int(hoff[-1])
        if total == 0:
            return
        self.stats.raw_hits += total

        out_site = cp.empty(total, dtype=cp.uint32)
        out_bases = cp.empty(total, dtype=cp.uint8)
        out_dedup = cp.empty(total, dtype=cp.uint8)
        if self.dedup:
            out_pk0 = cp.empty(total, dtype=cp.uint64)
            out_pk1 = cp.empty(total, dtype=cp.uint64)
            out_score = cp.empty(total, dtype=cp.int32)
            out_w0, out_w1, out_w2, out_w3 = (cp.empty(total, dtype=cp.uint64) for _ in range(4))
        else:
            out_pk0 = out_pk1 = out_score = out_w0 = out_w1 = out_w2 = out_w3 = cp.empty(1, dtype=cp.uint64)

        fn(
            grid,
            (THREADS,),
            (
                *common,
                hoff,
                out_site,
                out_bases,
                out_dedup,
                out_pk0,
                out_pk1,
                out_score,
                out_w0,
                out_w1,
                out_w2,
                out_w3,
            ),
        )

        owner = cp.repeat(cp.arange(n_units, dtype=cp.int32), nhit.astype(cp.int64))
        if bm is None:
            # Bulk mode: single cell 0, all exact
            mt = cp.zeros(total, dtype=cp.int32)
            cb = cp.zeros(total, dtype=cp.uint64)
        else:
            mt = bm.match[owner]
            cb = bm.cb[owner]

        is_p = out_dedup != 0
        is_s = ~is_p

        # --- Primary deduplicated hits ---
        if self.dedup and bool(is_p.any()):
            ex = cp.flatnonzero(is_p & (mt == 0))
            if ex.size:
                ex_cb = (
                    self.matcher.d_wl[cb[ex]]
                    if (self.matcher is not None and self.matcher.wl_yes)
                    else cb[ex].astype(cp.uint64)
                )
                col = _dedup_primary_gpu(
                    out_site[ex],
                    ex_cb,
                    out_bases[ex],
                    out_pk0[ex],
                    out_pk1[ex],
                    out_score[ex],
                    out_w0[ex],
                    out_w1[ex],
                    out_w2[ex],
                    out_w3[ex],
                )
                self._p_exact.append(tuple(a.get() for a in col))

            one = cp.flatnonzero(is_p & (mt == 1))
            if one.size:
                self._p_one.append(
                    (
                        out_site[one].get(),
                        cb[one].astype(cp.int32).get(),
                        out_bases[one].get(),
                        out_pk0[one].get(),
                        out_pk1[one].get(),
                        out_score[one].get(),
                        out_w0[one].get(),
                        out_w1[one].get(),
                        out_w2[one].get(),
                        out_w3[one].get(),
                    )
                )

            multi = cp.flatnonzero(is_p & (mt > 1))
            if multi.size and bm is not None:
                pos = np.searchsorted(bm.mm_rows, owner[multi].get())
                base_t = (
                    out_site[multi].get(),
                    np.zeros(int(multi.size), dtype=np.int32),
                    out_bases[multi].get(),
                    out_pk0[multi].get(),
                    out_pk1[multi].get(),
                    out_score[multi].get(),
                    out_w0[multi].get(),
                    out_w1[multi].get(),
                    out_w2[multi].get(),
                    out_w3[multi].get(),
                )
                self._p_multi.append((base_t, bm.mcb[pos], bm.mq[pos], bm.nm[pos]))

        # --- Non-dedup hits (supplementary records, or all records when dedup=False) ---
        if bool(is_s.any()):
            ex = cp.flatnonzero(is_s & (mt == 0))
            if ex.size:
                ex_cb = (
                    self.matcher.d_wl[cb[ex]]
                    if (self.matcher is not None and self.matcher.wl_yes)
                    else cb[ex].astype(cp.uint64)
                )
                s_u, c_u, b_u = _unpack_bases_gpu(out_site[ex], ex_cb, out_bases[ex])
                if s_u.size:
                    self._s_exact.append((s_u.get(), c_u.get(), b_u.get()))

            one = cp.flatnonzero(is_s & (mt == 1))
            if one.size:
                s_u, c_u, b_u = _unpack_bases_gpu(out_site[one], cb[one].astype(cp.int32), out_bases[one])
                if s_u.size:
                    self._s_one.append((s_u.get(), c_u.get(), b_u.get()))

            multi = cp.flatnonzero(is_s & (mt > 1))
            if multi.size and bm is not None:
                pos = np.searchsorted(bm.mm_rows, owner[multi].get())
                self._s_multi.append(
                    (out_site[multi].get(), out_bases[multi].get(), bm.mcb[pos], bm.mq[pos], bm.nm[pos])
                )

    def write(self, outdir: str | Path) -> AlleleStats:
        """Resolve 1MM barcodes globally, deduplicate per site, filter sites, and write ``cellsnp-lite`` files."""
        import cupy as cp

        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        matcher = self.matcher
        wl_yes = matcher is not None and matcher.wl_yes
        exact_cnt = matcher.exact_counts() if wl_yes else None
        wl = matcher.wl if wl_yes else None

        # Resolve 1MM chunks into packed uint64 barcodes
        p_parts = list(self._p_exact)
        self._p_exact.clear()
        if self._p_one and exact_cnt is not None and wl is not None:
            for ch in self._p_one:
                ok = exact_cnt[ch[1]] > 0
                if ok.any():
                    p_parts.append((ch[0][ok], wl[ch[1][ok]], *(c[ok] for c in ch[2:])))
            self._p_one.clear()
        if self._p_multi and exact_cnt is not None and wl is not None:
            for base_t, mcb, mq, nm in self._p_multi:
                best, accept = resolve_multi(mcb, mq, nm, exact_cnt)
                if accept.any():
                    p_parts.append((base_t[0][accept], wl[best[accept]], *(c[accept] for c in base_t[2:])))
            self._p_multi.clear()

        s_parts = list(self._s_exact)
        self._s_exact.clear()
        if self._s_one and exact_cnt is not None and wl is not None:
            for s_a, w_a, b_a in self._s_one:
                ok = exact_cnt[w_a] > 0
                if ok.any():
                    s_parts.append((s_a[ok], wl[w_a[ok]], b_a[ok]))
            self._s_one.clear()
        if self._s_multi and exact_cnt is not None and wl is not None:
            for s_a, b_raw, mcb, mq, nm in self._s_multi:
                best, accept = resolve_multi(mcb, mq, nm, exact_cnt)
                if accept.any():
                    cb_ok = wl[best[accept]]
                    s_ok, b_ok = s_a[accept], b_raw[accept]
                    b0 = b_ok & np.uint8(0x0F)
                    b1 = (b_ok >> np.uint8(4)) & np.uint8(0x0F)
                    k0, k1 = b0 < 5, b1 < 5
                    if k0.any():
                        s_parts.append((s_ok[k0], cb_ok[k0], b0[k0]))
                    if k1.any():
                        s_parts.append((s_ok[k1], cb_ok[k1], b1[k1]))
            self._s_multi.clear()

        # Optional barcode allow-list (--snp-barcodes)
        listed_gpu = None
        if self.barcode_names is not None and matcher is not None and matcher.cb_len:
            enc = [
                v
                for v in (_encode_barcode(x, matcher.cb_len, matcher.suffix) for x in self.barcode_names)
                if v is not None
            ]
            listed_gpu = cp.asarray(np.sort(np.asarray(enc, dtype=np.uint64)))

        def _filter_listed(cb_gpu):
            if listed_gpu is None:
                return cp.ones(cb_gpu.size, dtype=cp.bool_)
            if listed_gpu.size == 0 or cb_gpu.size == 0:
                return cp.zeros(cb_gpu.size, dtype=cp.bool_)
            j = cp.minimum(cp.searchsorted(listed_gpu, cb_gpu), listed_gpu.size - 1)
            return listed_gpu[j] == cb_gpu

        # Sort host parts by site so we can process ranges of sites within bounded VRAM
        p_cols = None
        if p_parts:
            p_cols = [np.concatenate([p[k] for p in p_parts]) for k in range(10)]
            del p_parts
            po = np.argsort(p_cols[0], kind="stable")
            p_cols = [c[po] for c in p_cols]
            del po
        s_cols = None
        if s_parts:
            s_cols = [np.concatenate([s[k] for s in s_parts]) for k in range(3)]
            del s_parts
            so = np.argsort(s_cols[0], kind="stable")
            s_cols = [c[so] for c in s_cols]
            del so

        ns = self.n_sites
        ref_sorted = self.ref[self.order]
        alt_sorted = self.alt[self.order]

        # Build site-range boundaries so each GPU pass processes <= SITE_SLICE_ROWS rows
        site_bounds = [0]
        if p_cols is not None and p_cols[0].size > SITE_SLICE_ROWS:
            p_sites = p_cols[0]
            pos = 0
            while pos < p_sites.size:
                nxt = min(p_sites.size, pos + SITE_SLICE_ROWS)
                if nxt >= p_sites.size:
                    break
                split_site = int(p_sites[nxt])
                if split_site <= site_bounds[-1]:
                    split_site = site_bounds[-1] + 1
                if split_site >= ns:
                    break
                site_bounds.append(split_site)
                pos = int(np.searchsorted(p_sites, split_site, side="left"))
        site_bounds.append(ns)

        bc_all = np.zeros((ns, 5), dtype=np.int64)
        kept_all = np.zeros(ns, dtype=bool)
        ref_call_all = np.zeros(ns, dtype=np.int8)
        alt_call_all = np.zeros(ns, dtype=np.int8)
        out_s, out_c, out_ad, out_dp, out_oth = [], [], [], [], []
        present_cells: list[np.ndarray] = []

        for s0, s1 in zip(site_bounds[:-1], site_bounds[1:], strict=True):
            if s1 <= s0:
                continue
            hit_s, hit_c, hit_b = [], [], []
            if p_cols is not None:
                lo = int(np.searchsorted(p_cols[0], s0, side="left"))
                hi = int(np.searchsorted(p_cols[0], s1, side="left"))
                if hi > lo:
                    pg = [cp.asarray(c[lo:hi]) for c in p_cols]
                    # Filter to listed barcodes before dedup (each barcode is an independent markdup group)
                    m_list = _filter_listed(pg[1])
                    if bool(m_list.any()):
                        pg = [x[m_list] for x in pg]
                        ded = _dedup_primary_gpu(*pg)
                        del pg
                        us, uc, ub = _unpack_bases_gpu(ded[0], ded[1], ded[2])
                        del ded
                        if us.size:
                            hit_s.append(us)
                            hit_c.append(uc)
                            hit_b.append(ub)
                    else:
                        del pg
            if s_cols is not None:
                lo = int(np.searchsorted(s_cols[0], s0, side="left"))
                hi = int(np.searchsorted(s_cols[0], s1, side="left"))
                if hi > lo:
                    sg_s = cp.asarray(s_cols[0][lo:hi])
                    sg_c = cp.asarray(s_cols[1][lo:hi])
                    sg_b = cp.asarray(s_cols[2][lo:hi])
                    m_list = _filter_listed(sg_c)
                    if bool(m_list.any()):
                        hit_s.append(sg_s[m_list])
                        hit_c.append(sg_c[m_list])
                        hit_b.append(sg_b[m_list])

            if not hit_s:
                kept, rc, ac = _call_sites(
                    np.zeros((s1 - s0, 5), dtype=np.int64),
                    ref_sorted[s0:s1],
                    alt_sorted[s0:s1],
                    self.min_count,
                    self.min_maf,
                )
                kept_all[s0:s1], ref_call_all[s0:s1], alt_call_all[s0:s1] = kept, rc, ac
                continue

            gs = cp.concatenate(hit_s).astype(cp.int64) if len(hit_s) > 1 else hit_s[0].astype(cp.int64)
            gc = cp.concatenate(hit_c) if len(hit_c) > 1 else hit_c[0]
            gb = cp.concatenate(hit_b).astype(cp.int64) if len(hit_b) > 1 else hit_b[0].astype(cp.int64)
            del hit_s, hit_c, hit_b

            if self.barcode_names is None and matcher is not None:
                present_cells.append(cp.unique(gc).get())

            ls = gs - s0
            bc_slice = cp.bincount(ls * 5 + gb, minlength=(s1 - s0) * 5)[: (s1 - s0) * 5]
            bc_h = bc_slice.reshape(s1 - s0, 5).get().astype(np.int64)
            bc_all[s0:s1] = bc_h
            kept, rc, ac = _call_sites(bc_h, ref_sorted[s0:s1], alt_sorted[s0:s1], self.min_count, self.min_maf)
            kept_all[s0:s1], ref_call_all[s0:s1], alt_call_all[s0:s1] = kept, rc, ac

            d_kept = cp.asarray(kept)
            k_mask = d_kept[ls]
            if not bool(k_mask.any()):
                continue
            gs, gc, gb, ls = gs[k_mask], gc[k_mask], gb[k_mask], ls[k_mask]
            d_ref, d_alt = cp.asarray(rc), cp.asarray(ac)
            is_alt = (gb == d_alt[ls]).astype(cp.int64)
            is_ref = (gb == d_ref[ls]).astype(cp.int64)
            is_dp = is_alt | is_ref

            order = cp.lexsort(cp.stack([gc.astype(cp.uint64), gs.astype(cp.uint64)]))
            gs, gc = gs[order], gc[order]
            is_alt, is_dp = is_alt[order], is_dp[order]
            new = cp.ones(gs.size, dtype=cp.bool_)
            new[1:] = (gs[1:] != gs[:-1]) | (gc[1:] != gc[:-1])
            first = cp.flatnonzero(new)
            m = int(first.size)
            ends = cp.empty(m, dtype=cp.int64)
            ends[:-1] = first[1:] - 1
            ends[-1] = gs.size - 1
            prev = cp.maximum(first - 1, 0)
            has_prev = first > 0

            cs_ad = cp.cumsum(is_alt)
            cs_dp = cp.cumsum(is_dp)
            ad_g = cs_ad[ends] - cp.where(has_prev, cs_ad[prev], 0)
            dp_g = cs_dp[ends] - cp.where(has_prev, cs_dp[prev], 0)
            tot_g = ends - first + 1
            oth_g = tot_g - dp_g

            out_s.append(gs[first].get())
            out_c.append(gc[first].get())
            out_ad.append(ad_g.get())
            out_dp.append(dp_g.get())
            out_oth.append(oth_g.get())
            del gs, gc, gb, ls, is_alt, is_ref, is_dp, order, new, first, ends

        del p_cols, s_cols

        site_arr = np.concatenate(out_s) if out_s else np.zeros(0, dtype=np.int64)
        cb_arr = np.concatenate(out_c) if out_c else np.zeros(0, dtype=np.uint64)
        ad_arr = np.concatenate(out_ad) if out_ad else np.zeros(0, dtype=np.int64)
        dp_arr = np.concatenate(out_dp) if out_dp else np.zeros(0, dtype=np.int64)
        oth_arr = np.concatenate(out_oth) if out_oth else np.zeros(0, dtype=np.int64)

        # Resolve output sample/cell list and map packed barcodes to 0-based column indices
        if matcher is None:
            names = [self.sample_name]
            ce = np.zeros(cb_arr.size, dtype=np.int64)
        elif self.barcode_names is not None:
            names = self.barcode_names
            cb_len = matcher.cb_len or 0
            vals = np.array(
                [
                    v if (v := _encode_barcode(x, cb_len, matcher.suffix)) is not None else -1
                    for x in names
                ],
                dtype=np.int64,
            )
            o_bc = np.argsort(vals, kind="stable")
            ce = o_bc[np.searchsorted(vals[o_bc], cb_arr.astype(np.int64))] if cb_arr.size else np.zeros(0, np.int64)
        else:
            present = np.unique(np.concatenate(present_cells)) if present_cells else np.zeros(0, dtype=np.uint64)
            names = decode_barcodes(present, matcher.cb_len or 0, suffix=matcher.suffix)
            ce = np.searchsorted(present, cb_arr) if cb_arr.size else np.zeros(0, dtype=np.int64)

        # Kept sites in original VCF input order, numbered from 0
        kept_rows = np.flatnonzero(kept_all)
        input_row = self.order[kept_rows]
        rank = np.argsort(input_row, kind="stable")
        ks = kept_rows[rank]
        rows_in = input_row[rank]

        new_index = np.zeros(ns, dtype=np.int64)
        new_index[ks] = np.arange(ks.size, dtype=np.int64)
        st = new_index[site_arr] if site_arr.size else np.zeros(0, dtype=np.int64)
        if st.size:
            o2 = np.lexsort((ce, st))
            st, ce = st[o2] + 1, ce[o2] + 1
            ad_arr, dp_arr, oth_arr = ad_arr[o2], dp_arr[o2], oth_arr[o2]
        else:
            st, ce = st + 1, ce + 1

        # Write cellSNP.base.vcf
        tc = bc_all.sum(axis=1)
        s_ad = bc_all[ks, alt_call_all[ks].astype(np.int64)] if ks.size else np.zeros(0, dtype=np.int64)
        s_dp = (s_ad + bc_all[ks, ref_call_all[ks].astype(np.int64)]) if ks.size else np.zeros(0, dtype=np.int64)
        s_oth = (tc[ks] - s_dp) if ks.size else np.zeros(0, dtype=np.int64)
        letters = "ACGTN"
        with open(outdir / "cellSNP.base.vcf", "w", encoding="utf-8") as fh:
            fh.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
            for idx_r, r_code, a_code, ad_v, dp_v, oth_v in zip(
                rows_in, ref_call_all[ks], alt_call_all[ks], s_ad, s_dp, s_oth, strict=True
            ):
                fh.write(
                    f"{self.chroms[idx_r]}\t{self.pos[idx_r]}\t.\t{letters[r_code]}\t{letters[a_code]}\t.\tPASS\t"
                    f"AD={ad_v};DP={dp_v};OTH={oth_v}\n"
                )

        # Write cellSNP.samples.tsv
        (outdir / "cellSNP.samples.tsv").write_text("".join(f"{x}\n" for x in names), encoding="utf-8")

        # Write cellSNP.tag.{AD,DP,OTH}.mtx
        for name, arr in (("AD", ad_arr), ("DP", dp_arr), ("OTH", oth_arr)):
            nz = np.flatnonzero(arr > 0)
            with open(outdir / f"cellSNP.tag.{name}.mtx", "wb") as fh:
                fh.write(b"%%MatrixMarket matrix coordinate integer general\n%\n")
                fh.write(f"{ks.size}\t{len(names)}\t{nz.size}\n".encode())
                for i in range(0, nz.size, ROWS_TEXT_CHUNK):
                    z = nz[i : i + ROWS_TEXT_CHUNK]
                    fh.write(_format_mtx_chunk(st[z], ce[z], arr[z]))

        self.stats.sites_kept = int(ks.size)
        self.stats.cells = len(names)
        if matcher is not None:
            self.stats.barcodes = matcher.summary()
        return self.stats
