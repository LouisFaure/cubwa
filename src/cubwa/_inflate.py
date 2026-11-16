"""Inflate a FASTQ file into shared memory slots, in a process of its own.

Run as a script by :mod:`cubwa.fastq` (not imported): the parent's main thread
keeps the GIL busy launching kernels, and a host thread there would inflate at a
fraction of its speed. Arguments: the file, the descriptor of a shared file that
holds ``n_slots`` slots of ``slot_bytes``, ``n_slots`` and ``slot_bytes``. The process fills free slots in
file order and writes ``"slot nbytes"`` lines to stdout (``"-1 0"`` at the end of
the file); the parent writes the number of a slot back on stdin once it has
used it.
"""

import mmap
import sys


def _open(path: str):
    if path.endswith(".gz"):
        try:
            from isal import igzip

            return igzip.open(path, "rb")
        except ImportError:
            import gzip

            return gzip.open(path, "rb")
    return open(path, "rb")  # noqa: SIM115


def main() -> None:
    path, fd, n_slots, slot_bytes = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    mm = mmap.mmap(fd, n_slots * slot_bytes)
    mv = memoryview(mm)
    free = list(range(n_slots))
    out = sys.stdout
    with _open(path) as f:
        while True:
            slot = free.pop(0) if free else int(sys.stdin.readline())
            base = slot * slot_bytes
            n = 0
            while n < slot_bytes:
                k = f.readinto(mv[base + n : base + slot_bytes])
                if not k:
                    break
                n += k
            if not n:
                out.write("-1 0\n")
                out.flush()
                return
            out.write(f"{slot} {n}\n")
            out.flush()


if __name__ == "__main__":
    main()
