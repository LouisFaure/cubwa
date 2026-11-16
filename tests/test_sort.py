"""The warp sorts of the kernels against bwa's ks_introsort (run by one thread), on the same arrangements."""

import cupy as cp
import numpy as np
import pytest

from cubwa import _kernels

_TEST = r"""
extern "C" __global__ void t_introsort(int n, unsigned long long* a, unsigned long long* b) {
    extern __shared__ unsigned char smx[];
    unsigned long long* sa = (unsigned long long*)smx;
    unsigned short* scr = (unsigned short*)(sa + n);
    int lane = threadIdx.x;
    unsigned long long *A = a + (long long)blockIdx.x * n, *B = b + (long long)blockIdx.x * n;
    for (int t = lane; t < n; t += 32) sa[t] = A[t];
    __syncwarp();
    warp_introsort_hi48(n, sa, scr);
    for (int t = lane; t < n; t += 32) A[t] = sa[t];
    __syncwarp();
    for (int t = lane; t < n; t += 32) sa[t] = B[t];
    __syncwarp();
    if (lane == 0)
        ks_introsort(n, sa, [](unsigned long long x, unsigned long long y) { return (x >> 16) < (y >> 16); });
    __syncwarp();
    for (int t = lane; t < n; t += 32) B[t] = sa[t];
}

extern "C" __global__ void t_bitonic(int n, unsigned long long* a, unsigned short* v, int* distinct) {
    extern __shared__ unsigned char smx[];
    unsigned long long* sa = (unsigned long long*)smx;
    unsigned short* sv = (unsigned short*)(sa + n);
    int lane = threadIdx.x;
    unsigned long long* A = a + (long long)blockIdx.x * n;
    unsigned short* V = v + (long long)blockIdx.x * n;
    for (int t = lane; t < n; t += 32) { sa[t] = A[t]; sv[t] = V[t]; }
    __syncwarp();
    bool d = warp_bitonic_sort(sa, sv, n);
    for (int t = lane; t < n; t += 32) { A[t] = sa[t]; V[t] = sv[t]; }
    if (lane == 0) distinct[blockIdx.x] = d;
}
"""


def _module():
    return cp.RawModule(code=_kernels.SOURCE + _TEST, options=("-std=c++14", "-DMAX_LEN=192"))


def _arrangements(rng, n, n_keys, rows=48):
    keys = rng.integers(0, n_keys, (rows, n)).astype(np.uint64)
    keys[rows // 4 : rows // 2] = np.sort(keys[rows // 4 : rows // 2], axis=1)  # sorted: bwa turns to comb sort
    keys[rows // 2 : 3 * rows // 4] = np.sort(keys[rows // 2 : 3 * rows // 4], axis=1)[:, ::-1]
    organ = np.concatenate([np.arange(n // 2), np.arange(n - n // 2)[::-1]]) % max(n_keys, 1)
    keys[-4:] = organ.astype(np.uint64)
    payload = np.stack([rng.permutation(n) for _ in range(rows)]).astype(np.uint64)
    return keys << np.uint64(16) | payload


@pytest.mark.parametrize("n", [2, 3, 17, 33, 100, 257, 1000, 3000])
@pytest.mark.parametrize("n_keys", [1, 3, 40, 1 << 40])
def test_warp_introsort_matches_ks_introsort(n, n_keys):
    a = _arrangements(np.random.default_rng(n * 7 + n_keys % 97), n, n_keys)
    got, want = cp.asarray(a), cp.asarray(a)
    _module().get_function("t_introsort")((a.shape[0],), (32,), (np.int32(n), got, want), shared_mem=n * 10)
    assert np.array_equal(got.get(), want.get())


@pytest.mark.parametrize("n", [1, 5, 64, 129, 1000])
def test_warp_bitonic_sort(n):
    rng = np.random.default_rng(n)
    keys = rng.integers(0, 1 << 50, (8, n)).astype(np.uint64)
    keys[4:, : n // 2] = keys[4:, n - n // 2 :] if n > 1 else keys[4:, :1]  # ties in half the rows
    vals = np.tile(np.arange(n, dtype=np.uint16), (8, 1))
    k, v, d = cp.asarray(keys), cp.asarray(vals), cp.zeros(8, cp.int32)
    _module().get_function("t_bitonic")((8,), (32,), (np.int32(n), k, v, d), shared_mem=n * 10)
    k, v, d = k.get(), v.get(), d.get()
    for r in range(8):
        assert np.array_equal(k[r], np.sort(keys[r]))
        assert np.array_equal(keys[r][v[r].astype(np.int64)], k[r])
        assert bool(d[r]) == (len(np.unique(keys[r])) == n)
