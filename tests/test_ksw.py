"""ksw_align2 on the GPU (striped Smith-Waterman as bwa's ksw_u8 and ksw_i16) against bwa's ksw.c."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest

LIB = Path(__file__).parent / "oracle" / "libksw.so"
pytestmark = pytest.mark.skipif(not LIB.exists(), reason="run tests/oracle/build.sh")

KSW_XBYTE, KSW_XSUBO, KSW_XSTART = 0x10000, 0x40000, 0x80000


class KswR(ctypes.Structure):
    _fields_ = [(f, ctypes.c_int) for f in ("score", "te", "qe", "score2", "te2", "tb", "qb")]


def bwa_ksw(q, t, mat, xtra):
    lib = ctypes.CDLL(str(LIB))
    lib.ksw_align2.restype = KswR
    qb, tb = (ctypes.c_uint8 * len(q))(*q), (ctypes.c_uint8 * len(t))(*t)
    m = (ctypes.c_int8 * 25)(*mat)
    r = lib.ksw_align2(len(q), qb, len(t), tb, 5, m, 6, 1, 6, 1, xtra, None)
    return [r.score, r.te, r.qe, r.score2, r.te2, r.tb, r.qb]


def jobs(rng, n, qlen):
    """Mates and windows as mem_matesw makes them: the mate somewhere in the window, mutated, or random."""
    out = []
    for i in range(n):
        t = rng.integers(0, 4, int(rng.integers(qlen, 4 * qlen)))
        if i % 5 == 4:  # no true hit
            q = rng.integers(0, 5, qlen)
        else:
            s = int(rng.integers(0, max(1, len(t) - qlen)))
            q = t[s : s + qlen].copy()
            if len(q) < qlen:
                q = np.concatenate([q, rng.integers(0, 4, qlen - len(q))])
            mut = rng.random(qlen) < rng.choice([0.0, 0.02, 0.1, 0.3])
            q[mut] = rng.integers(0, 5, int(mut.sum()))
            if i % 3 == 0:  # an indel, and a repeat of the mate elsewhere for score2
                k = int(rng.integers(10, qlen - 10))
                q = np.concatenate([q[:k], rng.integers(0, 4, int(rng.integers(1, 6))), q[k:]])[:qlen]
                if len(t) > 3 * qlen:
                    t[-qlen:] = q
        out.append((q.astype(np.uint8), t.astype(np.uint8)))
    return out


@pytest.mark.parametrize("byte", [True, False])
def test_ksw_align2_matches_bwa(byte):
    import cupy as cp

    from cubwa import _kernels
    from cubwa.extend import score_matrix
    from cubwa.options import MemOptions

    rng = np.random.default_rng(7 if byte else 8)
    qlen = 150 if byte else 180
    js = jobs(rng, 400, qlen)
    mat = score_matrix(1, 4)
    xtra = KSW_XSUBO | KSW_XSTART | 19 | (KSW_XBYTE if byte else 0)
    want = np.array([bwa_ksw(q, t, mat, xtra) for q, t in js])
    qoff = np.cumsum([0] + [len(q) for q, _ in js[:-1]])
    toff = np.cumsum([0] + [len(t) for _, t in js[:-1]])
    opt = MemOptions()
    iopt = cp.asarray([opt.a, opt.o_del, opt.e_del, opt.o_ins, opt.e_ins, opt.w, 5, 5, 100], dtype=cp.int32)
    b_cap = max(len(t) for _, t in js)
    out = cp.zeros(len(js) * 7, cp.int32)
    _kernels.kernel("ksw_test", 192)(
        ((len(js) * 32 + 63) // 64,),
        (64,),
        (
            np.int32(len(js)),
            cp.asarray(qoff, dtype=cp.int64),
            cp.asarray([len(q) for q, _ in js], dtype=cp.int32),
            cp.asarray(np.concatenate([q for q, _ in js])),
            cp.asarray(toff, dtype=cp.int64),
            cp.asarray([len(t) for _, t in js], dtype=cp.int32),
            cp.asarray(np.concatenate([t for _, t in js])),
            cp.asarray(np.full(len(js), xtra), dtype=cp.int32),
            cp.asarray(mat),
            iopt,
            cp.empty(len(js) * b_cap, cp.uint64),
            np.int32(b_cap),
            out,
        ),
    )
    got = out.get().reshape(-1, 7)
    bad = np.flatnonzero((got != want).any(axis=1))
    assert (want[:, 3] >= 0).any() and (want[:, 5] >= 0).any()  # score2 and starts are exercised
    assert bad.size == 0, f"{bad.size} jobs differ; first {bad[0]}: got {got[bad[0]]}, bwa {want[bad[0]]}"


def _pack(seq: np.ndarray) -> np.ndarray:
    """bwa's .pac: 4 bases per byte, the first in the high bits."""
    pad = (-len(seq)) % 4
    s = np.concatenate([seq, np.zeros(pad, np.uint8)]).reshape(-1, 4).astype(np.uint8)
    return (s[:, 0] << 6 | s[:, 1] << 4 | s[:, 2] << 2 | s[:, 3]).astype(np.uint8)


@pytest.mark.parametrize("same_gap", [False, True])
@pytest.mark.parametrize("seed", [1, 2])
def test_sw_u8_jobs_match_bwa(seed, same_gap):
    """The thread-per-job ksw_align2 (u8) on windows of a packed reference, both strands, mates reversed or not."""
    import cupy as cp

    from cubwa import _sw
    from cubwa.extend import score_matrix

    rng = np.random.default_rng(seed)
    qlen = 150 if seed == 1 else int(rng.integers(40, 240))
    js = jobs(rng, 600, qlen)
    for _, t in js:
        t[t > 3] = 0  # the .pac holds 2-bit bases (bwa stores N as a random base)
    for q, _ in js[::7]:
        q[rng.integers(0, qlen, 3)] = 5  # '-' in the read
    ref = np.concatenate([t for _, t in js])
    l_pac = len(ref)
    toff = np.cumsum([0] + [len(t) for _, t in js[:-1]])
    mat = score_matrix(1, 4)
    xtra = KSW_XSUBO | KSW_XSTART | 19 | KSW_XBYTE
    sj = np.zeros(len(js), _sw.SW_JOB_DTYPE)
    want = []
    for k, (q, t) in enumerate(js):
        r_or = k % 4
        is_rev = (r_or >> 1) != (r_or & 1)
        if k % 3 == 1:  # a window on the reverse strand: the reverse complement of t
            rb = 2 * l_pac - (toff[k] + len(t))
            tt = (3 - t[::-1]).astype(np.uint8)
        else:
            rb, tt = toff[k], t
        qq = np.where(q[::-1] < 4, 3 - q[::-1], 4).astype(np.uint8) if is_rev else q
        sj[k] = (rb, rb + len(t), k, k, r_or, 0)
        want.append(bwa_ksw(qq, tt, mat, xtra))
    want = np.array(want)
    tables = _sw.score_tables(mat, 6, 1, 6, 1)
    lut, hc, shift, mx_mat = tables
    out = cp.zeros(len(js), _sw.SW_OUT_DTYPE)
    fn = _sw.module(_sw.nseg_for(qlen), same_gap).get_function("sw_u8_jobs")  # bwa's gaps are the same
    fn(
        ((len(js) + 63) // 64,),
        (64,),
        (
            np.int32(len(js)),
            cp.asarray(sj),
            cp.asarray(np.concatenate([q for q, _ in js])),
            cp.asarray(np.cumsum([0] + [len(q) for q, _ in js[:-1]]), dtype=cp.int64),
            cp.asarray([len(q) for q, _ in js], dtype=cp.int32),
            cp.asarray(_pack(ref)),
            np.int64(l_pac),
            cp.asarray(lut),
            cp.asarray(hc),
            np.int32(shift),
            np.int32(mx_mat),
            np.int32(1),
            np.int32(19),
            out,
        ),
    )
    o = out.get()
    got = np.stack([o[f] for f in ("score", "te", "qe", "score2", "te2", "tb", "qb")], axis=1)
    ok = o["status"] == 0
    assert ok.mean() > 0.95
    bad = np.flatnonzero(ok & (got != want).any(axis=1))
    assert (want[:, 3] >= 0).any() and (want[:, 5] >= 0).any()
    assert bad.size == 0, f"{bad.size} jobs differ; first {bad[0]}: got {got[bad[0]]}, bwa {want[bad[0]]}"
