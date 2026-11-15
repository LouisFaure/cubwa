"""The GPU FASTQ reader gives the batches of bwa (the pure-Python reference reader)."""

from __future__ import annotations

import gzip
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
