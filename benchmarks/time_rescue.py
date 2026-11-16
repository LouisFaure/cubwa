"""Time pe_jobs per group on one FASTQ pair (kernels warmed on the first group)."""

import sys
import time

import cupy as cp

from cubwa.fastq import read_groups
from cubwa.index import BwaIndex
from cubwa.mem import align_regions
from cubwa.options import MemOptions
from cubwa.pe import pe_jobs, pestat

idx = BwaIndex.load(sys.argv[1])
opt = MemOptions()
first = True
for b in read_groups(sys.argv[2], sys.argv[3], chunk_size=opt.chunk_size):
    rr = align_regions(idx, b, opt)
    pes, pb = pestat(idx, rr, b.bwa_batches, opt)
    if first:
        pe_jobs(idx, b, rr, pes, pb, opt)
        first = False
    cp.cuda.Device().synchronize()
    t = time.perf_counter()
    pe_jobs(idx, b, rr, pes, pb, opt)
    cp.cuda.Device().synchronize()
    print(f"{len(b) // 2} pairs: pe_jobs {time.perf_counter() - t:.2f} s", flush=True)
