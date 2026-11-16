"""Time each step of ``cubwa mem`` over a whole run, with a GPU sync after each step.

Prints seconds per step (summed over groups), wall time, and the peak of the
CuPy memory pool. The syncs serialise host and GPU work, so the total is an
upper bound of the real run.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import cupy as cp

from cubwa.chain import chain_reads, filter_chains
from cubwa.extend import extend_chains
from cubwa.fastq import read_groups
from cubwa.finalize import dedup_regions, from_extension
from cubwa.index import BwaIndex
from cubwa.options import MemOptions
from cubwa.output import bam_header, bam_records, reg2aln, sam_header, se_jobs
from cubwa.pe import pe_jobs, pestat
from cubwa.seeds import collect_intervals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index")
    p.add_argument("r1")
    p.add_argument("r2", nargs="?")
    p.add_argument("-o", "--out", default="/dev/null")
    p.add_argument("-K", type=int, default=10_000_000)
    p.add_argument("--group", type=int, default=100_000_000)
    a = p.parse_args()
    from cubwa.bamout import BamWriter

    opt = MemOptions(chunk_size=a.K)
    pool = cp.get_default_memory_pool()
    t = defaultdict(float)
    peak = 0
    t0 = time.perf_counter()

    def step(name, fn, *args):
        nonlocal peak
        s = time.perf_counter()
        r = fn(*args)
        cp.cuda.Device().synchronize()
        t[name] += time.perf_counter() - s
        peak = max(peak, pool.total_bytes())
        return r

    index = step("index", BwaIndex.load, a.index)
    groups = read_groups(a.r1, a.r2, chunk_size=opt.chunk_size, group_bases=a.group)
    with BamWriter(a.out, level=2) as w:  # compresses in a thread: "bgzf" is the time to queue
        w.write(bam_header(index, sam_header(index)))
        while True:
            b = step("read", next, groups, None)
            if b is None:
                break
            iv = step("seed", collect_intervals, index, b.codes, b.offsets, b.lengths, opt)
            ch = step("chain", chain_reads, index, iv, b.lengths, opt)
            ch = step("filter", filter_chains, ch, b.lengths, opt)
            del iv
            rg = step("extend", extend_chains, index, b.codes, b.offsets, b.lengths, ch, opt)
            del ch
            rr = step("dedup", dedup_regions, index, b.codes, b.offsets, b.lengths, from_extension(rg), opt)
            del rg
            if a.r2 is None:
                jb = step("se_jobs", se_jobs, rr, b.first_id, opt)
            else:
                pes, pb = step("pestat", pestat, index, rr, b.bwa_batches, opt)
                jb = step("pe_jobs", pe_jobs, index, b, rr, pes, pb, opt)
            del rr
            al = step("reg2aln", reg2aln, index, b.codes, b.offsets, b.lengths, jb, opt)
            out = step("bam_records", bam_records, index, b, jb, al, None, 0, a.r2 is not None)
            del jb, al
            step("bgzf", w.write, out)
            del out, b
    t["close"] = 0.0
    wall = time.perf_counter() - t0
    for k, v in t.items():
        print(f"{k:12s} {v:8.2f}")
    print(f"{'sum':12s} {sum(t.values()):8.2f}\n{'wall':12s} {wall:8.2f}\npeak pool {peak / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
