import gzip
import zlib

import cupy as cp
import numpy as np

from cubwa.bamout import BamWriter, _crc32_spans


def test_crc32_spans_match_zlib():
    rng = np.random.default_rng(0)
    h = rng.integers(0, 256, 300_000, dtype=np.uint8)
    off = np.array([0, 1, 5, 100, 1000, 70_000, 200_000, 3])
    size = np.array([0, 1, 31, 33, 65_280, 65_280, 12_345, 64])
    got = _crc32_spans(cp.asarray(h), cp.asarray(off), cp.asarray(size)).get()
    assert [int(c) for c in got] == [zlib.crc32(h[o : o + n].tobytes()) for o, n in zip(off, size, strict=True)]


def test_writer_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr("cubwa.bamout.PIECE_BYTES", 3 * 0xFF00)  # several pieces per write
    rng = np.random.default_rng(1)
    parts = [rng.integers(0, 4, n, dtype=np.uint8) + 65 for n in (10, 70_000, 0, 500_000, 1, 0xFF00)]
    with BamWriter(tmp_path / "x.gz") as w:
        w.write(b"head")
        for p in parts:
            w.write(cp.asarray(p))
    assert gzip.decompress((tmp_path / "x.gz").read_bytes()) == b"head" + b"".join(p.tobytes() for p in parts)


def test_writer_leaves_out_eof_on_error(tmp_path):
    """A run that fails leaves a file that reads as truncated, not a whole BAM file with fewer records."""
    from cubam.bgzf import EOF_BLOCK

    whole, cut = tmp_path / "whole.bgzf", tmp_path / "cut.bgzf"
    data = np.random.default_rng(0).integers(0, 4, 100_000, dtype=np.uint8)
    with BamWriter(whole) as w:
        w.write(cp.asarray(data))
    try:
        with BamWriter(cut) as w:
            w.write(cp.asarray(data))
            raise RuntimeError("the reads ended early")
    except RuntimeError:
        pass
    assert whole.read_bytes().endswith(EOF_BLOCK)
    assert not cut.read_bytes().endswith(EOF_BLOCK)
    assert gzip.decompress(cut.read_bytes()) == data.tobytes()
