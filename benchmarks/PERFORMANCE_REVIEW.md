Performance review of `d47cb01`, 2026-11-15.

The speed work has paid off. Fresh runs are about 5.1x faster on ATAC and
3.2x faster on WGS than the original recorded whole-aligner baseline.
Peak GPU memory has barely improved. A temporary prototype reduced that
peak by 19% on ATAC and 14% on WGS without a meaningful runtime change.
No production source was changed during this review.

Measurements use the allocated A100 80 GB PCIe, 6 CPUs and 96 GiB host RAM.
Inputs are the existing GRCh38 5M-pair datasets. Runs keep `-K 10000000`,
100 Mb GPU groups, compression level 2 and the benchmark read group.
Each new timing below is one run with existing kernel and filesystem caches.
Small timing differences need repeated measurements before claiming a gain.
GPU peaks come from the existing NVML monitor at 100 ms intervals.

| Dataset | Version | Wall time | Peak GPU | Peak host RSS |
|---|---|---:|---:|---:|
| ATAC 5M | Recorded `d61d888-dirty` | 113.83 s | 43.80 GiB | 12.12 GiB |
| ATAC 5M | Current `d47cb01`, fresh run | 22.54 s | 43.78 GiB | 1.53 GiB |
| ATAC 5M | Temporary memory prototype | 22.43 s | 35.42 GiB | 1.62 GiB |
| WGS 5M | Recorded `d61d888-dirty` | 124.50 s | 33.98 GiB | 12.12 GiB |
| WGS 5M | Current `d47cb01`, fresh run | 38.88 s | 33.28 GiB | 1.51 GiB |
| WGS 5M | Temporary memory prototype | 38.44 s | 28.62 GiB | 1.49 GiB |

The historical Parabricks runs took 52.51 s on ATAC and 51.59 s on WGS,
with about 37.5 GiB GPU memory. Current cubwa is faster end to end on these
inputs. Parabricks spent about 25 s before alignment, so this comparison
does not establish faster alignment kernels. Parabricks was not rerun here.
The benchmark README predates the latest optimizations.

Validation: all 25 existing tests passed. The complete SAM record streams
from both fresh BAMs match the saved bwa references by SHA-256.
The temporary prototype also matches, including record order and all tags.
That covers 10,000,208 ATAC records and 10,000,006 WGS records per version.

The recent commits address the original bottlenecks in a sensible order:

| Change | Evidence recorded in the commit |
|---|---|
| `160219f`: plan SW jobs, batch SW, replay rescue, keep fallback | `pe_jobs` 13.6 to 1.7 s per 1M pairs |
| `85a757b`: warp CIGAR alignment with shared DP/backtrack storage | `reg2aln` 1.68 to 0.20 s per 1M WGS pairs |
| `e982e0e`: warp fallback for reads overflowing the first seed pass | Seeding 1.97 to 1.46 s per 1M WGS pairs |
| `d47cb01`: pinned index reads and extension launch bounds | Index load 4.6 to 0.7 s, extension 12% faster |

Those are historical stage measurements, not isolated A/B reruns in this review.
The fresh whole-aligner runs and correctness checks support the combined result.

Current stage timings were measured by wrapping calls in the real `mem()`
path and synchronizing at stage boundaries. They include host work inside
each call and profiling overhead. They are diagnostic timings, not pure
kernel timings or an additive breakdown of the uninstrumented wall time.

| Stage | ATAC 5M | WGS 5M |
|---|---:|---:|
| Seeding | 1.49 s | 7.13 s |
| Chaining | 1.25 s | 3.07 s |
| Filtering | 0.44 s | 0.57 s |
| Extension | 2.75 s | 8.67 s |
| Deduplication and patching | 2.26 s | 1.35 s |
| Insert-size statistics | 0.11 s | 0.13 s |
| Mate rescue and pairing, including allocations | 9.55 s | 10.32 s |
| Rescue portion of the preceding row | 6.30 s | 7.87 s |
| CIGAR/NM/MD | 0.25 s | 1.06 s |

The best next steps, in order:

1. **Land the memory lifetime and job-sizing changes after a focused review.**
   [The production loop](../src/cubwa/mem.py) retains intervals and chains
   through later stages. It also retains the previous regions, jobs and
   alignments while computing the next group. Release them after their last use.
   In [pe_jobs](../src/cubwa/pe.py), allocate output jobs after rescue and size
   the buffer from the actual post-rescue region counts plus three slots per read.
   The current buffer uses rescue capacity and overlaps all rescue work.
   On ATAC it reserves up to 6.06 GiB, then returns about 0.29 GiB of jobs.
   The prototype combines these changes with the histogram change below.
   The measured savings belong to that combination, not any one edit.

2. **Remove the large histogram workspace from chain compaction.**
   [Chains.take](../src/cubwa/chain.py) calls `cp.bincount` to rebuild read offsets.
   Allocation traces show a 4.78 GiB workspace on ATAC and 1.61 GiB on WGS.
   Filtering already knows the selected-chain count per read, `n_sel`.
   Pass those counts through and prefix-sum them instead.
   The prototype uses `searchsorted` on the ordered read IDs for this call path.
   A production change should preserve the general `Chains.take` contract.
   This is primarily a memory improvement because filtering is already fast.

3. **Use compact CIGAR/MD storage with a checked overflow path.**
   [reg2aln](../src/cubwa/output.py) reserves `span + 3` CIGAR words and
   `4 * span + 16` MD bytes per mapped job. In the first full WGS group,
   these arrays reserve 3.19 GiB but use about 12.8 MiB. ATAC reserves
   3.25 GiB and uses about 30.2 MiB. Try small per-job buffers followed by
   compaction, with an exact allocation/retry for overflowing alignments.
   Another option is bounded chunks of jobs. Avoid an unchecked fixed cap.
   This should reduce allocation traffic and retained memory. Large speed
   gains from the CIGAR kernels alone are unlikely at their current cost.

4. **Bound mate-rescue storage and the total working set.**
   [_regrow](../src/cubwa/pe.py) reserves up to 7.56 GiB of ATAC regions,
   using `count + 4 * min(mate_count, max_matesw)` slots per read.
   Process rescue/pairing in bounded slices after computing insert statistics
   for the complete original bwa batches. Alternatively, use a common-case
   capacity plus an overflow queue and retain the existing fallback semantics.
   Smaller GPU groups, such as 50 Mb, are a simpler experiment.
   Keep `-K` fixed because changing it changes insert-size estimation.
   Measure the throughput cost. Neither approach has been benchmarked here.

5. **Optimize the kernels that now dominate runtime.**
   WGS extension, seeding and rescue deserve the next profiling pass.
   ATAC rescue/pairing and deduplication are the main targets.
   The compiled 150 bp `sw_u8_jobs` uses 250 registers per thread at a
   256-thread launch. Test smaller blocks, reduced live state and length/work
   buckets, with profiler evidence for occupancy and memory traffic.
   The 192-base seeding build reports 12,544 bytes of local storage per thread.
   Check the two interval arrays and fallback frequency before changing the
   first-pass capacity or the thread/warp split.
   Local storage includes explicit arrays, so these figures alone do not
   establish register spills or a measured stall cause.
   Extension already uses 64 registers. Further register limits need an A/B
   check for spill cost. Preserve seed order, tie rules, Z-drop and rescue replay.

6. **Reduce intermediate traffic after the larger allocations are fixed.**
   [Chaining](../src/cubwa/chain.py) materializes repeated owner arrays,
   gathers and global sort keys. Fuse compaction/scatter operations and reuse
   scratch where lifetimes permit. Preserve hit order within each chain.
   Bounded BGZF compression chunks are another memory experiment: the WGS
   subset trace shows compression temporary buffers above 2 GiB.
   Stream overlap comes later because multiple in-flight groups can raise peak
   memory. Insert-size statistics and BAM record generation are small costs
   in these profiles and are lower priorities.

Memory accounting also needs a small benchmark correction.
[profile_mem.py](profile_mem.py) deletes arrays earlier than production,
samples reserved pool bytes only at stage returns, and omits conversion work
from the named deduplication timing. It assigns zero to writer-close time.
[bench_stages.py](bench_stages.py) retains several stages together and repeats
the same peak sample three times. Neither script substitutes for measuring
the real command.

The allocation trace observed peak live CuPy allocations of 27.05 GiB on
ATAC and 17.61 GiB on WGS. Reserved pool peaks were 42.63 and 30.20 GiB.
These are from instrumented runs and exclude allocations outside the pool.
The gap shows that cached blocks and allocation reuse deserve attention.
Deleting arrays makes blocks reusable but does not necessarily return them
to CUDA. Compare live bytes, reserved bytes and NVML peaks separately.
Prefer predictable workspace sizes over flushing the entire pool every stage.

Reproduction artifacts are in `benchmarks/work/review_d47cb01/`:
`results.jsonl`, `correctness.json`, `prototype_correctness.json`,
`atac5M_allocations.json`, `wgs5M_allocations.json`, `kernel_resources.json`,
`inspect_run.py` and `probe_memory.py`. This directory is ignored by Git.
The prototype changes functions only inside the temporary Python process.
