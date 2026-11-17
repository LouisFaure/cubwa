"""Inflate a FASTQ file into shared memory slots, in a process of its own.

Run as a script by :mod:`cubwa.fastq` (not imported): the parent's main thread
keeps the GIL busy launching kernels, and a host thread there would inflate at a
fraction of its speed. Arguments: the input, either the descriptor the parent
opened (a file, a pipe or standard input) or an http, https or ftp URL that
this process downloads, the descriptor of a shared file that
holds ``n_slots`` slots of ``slot_bytes``, ``n_slots`` and ``slot_bytes``. The process fills free slots in
file order and writes ``"slot nbytes"`` lines to stdout (``"-1 0"`` at the end of
the file); the parent writes the number of a slot back on stdin once it has
used it.
"""

import io
import mmap
import os
import sys

GZIP_MAGIC = b"\x1f\x8b"


class _Prefixed(io.RawIOBase):
    """The bytes already read from a stream, then the rest of it: pipes cannot seek back."""

    def __init__(self, head: bytes, f):
        self.head, self.f = head, f

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        if self.head:
            n = min(len(b), len(self.head))
            b[:n] = self.head[:n]
            self.head = self.head[n:]
            return n
        return self.f.readinto(b)


URL_SCHEMES = ("http://", "https://", "ftp://")
TIMEOUT = 120  # seconds without data before a download fails


def _source(arg: str):
    if arg.startswith(URL_SCHEMES):
        from urllib.request import urlopen

        return io.BufferedReader(urlopen(arg, timeout=TIMEOUT), 1 << 20)
    return os.fdopen(int(arg), "rb", buffering=1 << 20)


def _open(arg: str):
    """The input, inflated when it starts as gzip does (whatever its name)."""
    f = _source(arg)
    head = f.read(2)
    if head != GZIP_MAGIC:
        return io.BufferedReader(_Prefixed(head, f), 1 << 20)
    raw = io.BufferedReader(_Prefixed(head, f), 1 << 20)
    try:
        from isal import igzip

        return igzip.IGzipFile(fileobj=raw, mode="rb")
    except ImportError:
        import gzip

        return gzip.GzipFile(fileobj=raw, mode="rb")


def main() -> None:
    source = sys.argv[1]
    fd, n_slots, slot_bytes = (int(x) for x in sys.argv[2:5])
    mm = mmap.mmap(fd, n_slots * slot_bytes)
    mv = memoryview(mm)
    free = list(range(n_slots))
    out = sys.stdout
    with _open(source) as f:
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
