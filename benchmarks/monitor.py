"""Run a command and record its wall time, peak host memory and peak GPU memory.

Host memory is the summed RSS of the whole process tree (bwa threads,
Parabricks child processes), sampled every ``--interval`` seconds. GPU memory
is the device memory in use above what was in use before the start. The
result is appended as one JSON line to ``--out``.

``--max-rss`` kills the tree when its RSS passes the limit, so a run cannot
take the SLURM job (and this session) down with it.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import time

import psutil
import pynvml


def tree_rss(proc: psutil.Process) -> int:
    total = 0
    try:
        procs = [proc, *proc.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    for p in procs:
        with contextlib.suppress(psutil.NoSuchProcess):
            total += p.memory_info().rss
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--interval", type=float, default=0.1)
    p.add_argument("--max-rss", type=float, default=85, help="GiB")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--stdout", help="file for the command's stdout")
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd

    pynvml.nvmlInit()
    dev = pynvml.nvmlDeviceGetHandleByIndex(a.gpu)
    gpu0 = pynvml.nvmlDeviceGetMemoryInfo(dev).used
    limit = a.max_rss * 2**30
    out = open(a.stdout, "wb") if a.stdout else None  # noqa: SIM115 - closed after the run
    t0 = time.perf_counter()
    child = subprocess.Popen(cmd, stdout=out, start_new_session=True)
    proc = psutil.Process(child.pid)
    peak_rss = peak_gpu = 0
    killed = False
    while child.poll() is None:
        rss = tree_rss(proc)
        peak_rss = max(peak_rss, rss)
        peak_gpu = max(peak_gpu, pynvml.nvmlDeviceGetMemoryInfo(dev).used - gpu0)
        if rss > limit:
            os.killpg(child.pid, signal.SIGKILL)
            killed = True
        time.sleep(a.interval)
    wall = time.perf_counter() - t0
    if out:
        out.close()
    rec = {
        "name": a.name,
        "wall_s": round(wall, 2),
        "peak_rss_gib": round(peak_rss / 2**30, 2),
        "peak_gpu_gib": round(max(peak_gpu, 0) / 2**30, 2),
        "returncode": child.returncode,
        "killed_for_memory": killed,
        "cmd": " ".join(cmd),
    }
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))
    raise SystemExit(child.returncode)


if __name__ == "__main__":
    main()
