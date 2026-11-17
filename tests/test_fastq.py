"""The GPU FASTQ reader gives the batches of bwa (the pure-Python reference reader)."""

from __future__ import annotations

import gzip
import os
import sys
import threading
from pathlib import Path

import fastq_reference as ref
import numpy as np
import pytest

from cubwa.fastq import read_batches

DATA = Path(__file__).parent / "data" / "generated"
R1, R2 = DATA / "sim_R1.fq.gz", DATA / "sim_R2.fq.gz"

pytestmark = pytest.mark.skipif(not R1.exists(), reason="run scripts/make_test_data.sh")


def same_batches(got, want):
    got, want = list(got), list(want)
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        assert g.first_id == w.first_id
        assert np.array_equal(g.lengths.get(), w.lengths)
        assert np.array_equal(g.offsets.get(), w.offsets)
        assert np.array_equal(g.codes.get(), w.codes)
        assert np.array_equal(g.quals.get(), w.quals)
        names = g.names.get().tobytes()
        no, nl = g.name_offsets.get(), g.name_lengths.get()
        assert [names[o : o + n] for o, n in zip(no, nl, strict=True)] == w.names


@pytest.mark.parametrize("chunk_size", [10_000_000, 100_000, 12_345])
def test_pairs(chunk_size):
    same_batches(
        read_batches(R1, R2, chunk_size=chunk_size, chunk_bytes=1 << 20),
        ref.read_batches(R1, R2, chunk_size=chunk_size),
    )


@pytest.mark.parametrize("chunk_size", [100_000, 12_345])
def test_single(chunk_size):
    same_batches(
        read_batches(R1, chunk_size=chunk_size, chunk_bytes=777_777), ref.read_batches(R1, chunk_size=chunk_size)
    )


def test_names_crlf_and_no_final_newline(tmp_path):
    fq = tmp_path / "r.fq.gz"
    recs = b"@a/1 c\r\nACGTN\r\n+\r\nIIIII\r\n@b/2\nacgu-\n+\nJJJJJ\n@c\tx\nTT\n+\nII"
    fq.write_bytes(gzip.compress(recs))
    (b,) = read_batches(fq)
    names = b.names.get().tobytes()
    assert [names[o : o + n] for o, n in zip(b.name_offsets.get(), b.name_lengths.get(), strict=True)] == [
        b"a",
        b"b",
        b"c",
    ]
    assert b.codes.get().tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 4, 5, 3, 3]
    assert b.lengths.get().tolist() == [5, 5, 2]


def test_rejects_multiline_fasta(tmp_path):
    fq = tmp_path / "r.fa.gz"
    fq.write_bytes(gzip.compress(b">a\nACGT\nACGT\n>b\nAC\n"))
    with pytest.raises(ValueError):
        list(read_batches(fq))


def test_groups_keep_bwa_batches():
    from cubwa.fastq import read_groups

    want = list(ref.read_batches(R1, R2, chunk_size=100_000))
    groups = list(read_groups(R1, R2, chunk_size=100_000, group_bases=1_000_000, chunk_bytes=1 << 20))
    assert len(groups) < len(want)
    sizes = [int(n) for g in groups for n in np.diff(g.bwa_batches)]
    assert sizes == [len(w) for w in want]
    codes = np.concatenate([g.codes.get() for g in groups])
    assert np.array_equal(codes, np.concatenate([w.codes for w in want]))
    offsets = np.concatenate([g.offsets.get() for g in groups[:1]])
    assert offsets[-1] + groups[0].lengths.get()[-1] == groups[0].codes.shape[0]


def _fill(path_or_fd, data: bytes) -> threading.Thread:
    """Write data to a pipe from a thread, as a process upstream would."""

    def run():
        with open(path_or_fd, "wb") as f:
            f.write(data)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


@pytest.mark.parametrize("gz", [True, False], ids=["gzip", "plain"])
def test_named_pipe(tmp_path, gz):
    """A pipe has no name to tell gzip by, and cannot be opened twice: as <(fasterq-dump ...) gives."""
    fifo = tmp_path / "reads"
    os.mkfifo(fifo)
    _fill(fifo, R1.read_bytes() if gz else gzip.decompress(R1.read_bytes()))
    same_batches(read_batches(fifo, chunk_size=100_000, chunk_bytes=777_777), ref.read_batches(R1, chunk_size=100_000))


def test_stdin(monkeypatch):
    r, w = os.pipe()
    with os.fdopen(r, "rb") as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        _fill(w, R1.read_bytes())
        same_batches(read_batches("-", chunk_size=100_000), ref.read_batches(R1, chunk_size=100_000))


@pytest.mark.parametrize("chunk_size", [10_000_000, 12_345])
def test_interleaved_as_two_files(chunk_size):
    """bwa -p cuts the batches of one file, at an even read count: the pairs of R1 and R2, in the same batches."""
    interleaved = DATA / "sim_interleaved.fq.gz"
    if not interleaved.exists():
        pytest.skip("run scripts/make_test_data.sh")
    same_batches(
        read_batches(interleaved, chunk_size=chunk_size, chunk_bytes=1 << 20, interleaved=True),
        ref.read_batches(R1, R2, chunk_size=chunk_size),
    )


@pytest.mark.parametrize(
    "recs, match",
    [
        (b"@a/1\nAC\n+\nII\n@a/2\nAC\n+\nII\n@b\nAC\n+\nII\n@bb\nAC\n+\nII\n", "different names"),
        (b"@a/1\nAC\n+\nII\n@a/2\nAC\n+\nII\n@b\nAC\n+\nII\n", "without its mate"),
    ],
    ids=["names", "odd"],
)
def test_interleaved_rejects_single_reads(tmp_path, recs, match):
    fq = tmp_path / "i.fq"
    fq.write_bytes(recs)
    with pytest.raises(ValueError, match=match):
        list(read_batches(fq, interleaved=True))


def test_url(tmp_path):
    """An http URL is downloaded as it is read, as ffq's links to ENA are."""
    import functools
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(DATA))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}/{R1.name}"
        try:
            same_batches(read_batches(url, chunk_size=100_000), ref.read_batches(R1, chunk_size=100_000))
        finally:
            server.shutdown()
