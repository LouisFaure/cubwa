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
