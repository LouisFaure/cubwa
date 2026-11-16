"""Time the cubwa stages that exist so far, on one FASTQ pair, batch by batch.

Reports per stage the GPU time over all batches, the reads per second, and
the peak GPU memory of the CuPy pool (index included), as one JSON line in
``--out``. Reading the FASTQ (host inflate, GPU parsing) is timed apart.
"""

from __future__ import annotations

import argparse
import json
import time

import cupy as cp

from cubwa.chain import chain_reads, filter_chains
from cubwa.extend import extend_chains
from cubwa.fastq import read_groups
from cubwa.index import BwaIndex
from cubwa.seeds import collect_intervals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("index")
    p.add_argument("r1")
    p.add_argument("r2", nargs="?")
    p.add_argument("-K", type=int, default=10_000_000)
    p.add_argument("--group", type=int, default=100_000_000, help="bases per GPU group of bwa batches")
    a = p.parse_args()

    pool = cp.get_default_memory_pool()
    t = time.perf_counter()
    idx = BwaIndex.load(a.index, sa=True, pac=True)
    cp.cuda.Device().synchronize()
    t_index = time.perf_counter() - t
    index_gib = pool.used_bytes() / 2**30

    n_reads = n_seeds = 0
    n_chains = 0
    n_kept = 0
    n_regions = 0
    t_read = t_seed = t_chain = t_flt = t_ext = 0.0
    peak = pool.used_bytes()
    batches = read_groups(a.r1, a.r2, chunk_size=a.K, group_bases=a.group)
    warm = True
    while True:
        t = time.perf_counter()
        b = next(batches, None)
        t_read += time.perf_counter() - t
        if b is None:
            break
        if warm:  # compile the kernels outside the timing
            w = collect_intervals(idx, b.codes[: int(b.offsets[1])], b.offsets[:1], b.lengths[:1])
            k = filter_chains(chain_reads(idx, w, b.lengths[:1]), b.lengths[:1])
            extend_chains(idx, b.codes, b.offsets[:1], b.lengths[:1], k)
            warm = False
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        iv = collect_intervals(idx, b.codes, b.offsets, b.lengths)
        cp.cuda.Device().synchronize()
        t_seed += time.perf_counter() - t
        t = time.perf_counter()
        ch = chain_reads(idx, iv, b.lengths)
        cp.cuda.Device().synchronize()
        t_chain += time.perf_counter() - t
        n_chains += len(ch)
        t = time.perf_counter()
        kept = filter_chains(ch, b.lengths)
        cp.cuda.Device().synchronize()
        t_flt += time.perf_counter() - t
        n_kept += len(kept)
        t = time.perf_counter()
        rg = extend_chains(idx, b.codes, b.offsets, b.lengths, kept)
        cp.cuda.Device().synchronize()
        t_ext += time.perf_counter() - t
        n_regions += len(rg)
        peak = max(peak, pool.used_bytes(), pool.total_bytes())
        peak = max(peak, pool.used_bytes(), pool.total_bytes())
        peak = max(peak, pool.used_bytes(), pool.total_bytes())
        n_reads += len(b)
        n_seeds += len(iv)
        del iv, ch, kept, rg

    rec = {
        "name": a.name,
        "reads": n_reads,
        "index_load_s": round(t_index, 2),
        "index_gpu_gib": round(index_gib, 2),
        "fastq_read_s": round(t_read, 2),
        "stages": {
            "seeding": {
                "s": round(t_seed, 3),
                "reads_per_s": round(n_reads / t_seed),
                "intervals": n_seeds,
            },
            "chaining": {"s": round(t_chain, 3), "reads_per_s": round(n_reads / t_chain), "chains": n_chains},
            "filtering": {"s": round(t_flt, 3), "reads_per_s": round(n_reads / t_flt), "chains_left": n_kept},
            "extension": {"s": round(t_ext, 3), "reads_per_s": round(n_reads / t_ext), "regions": n_regions},
        },
        "peak_gpu_pool_gib": round(peak / 2**30, 2),
    }
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
