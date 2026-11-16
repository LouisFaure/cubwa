"""The compact index holds the counts and SA values of bwa's files."""

from __future__ import annotations

import numpy as np
import pytest

from cubwa import index as cubwa_index
from cubwa.index import BwaIndex

cp = pytest.importorskip("cupy")


@pytest.fixture
def small_chunks(monkeypatch):
    """Staging chunks of a few hundred bytes, so units straddle them."""
    monkeypatch.setattr(cubwa_index, "CHUNK", 448)


def test_compact_sa(tmp_path, small_chunks):
    rng = np.random.default_rng(1)
    seq_len, sa_intv = 4000 * 32 - 5, 32
    n_sa = (seq_len + sa_intv) // sa_intv
    values = rng.integers(0, 1 << 33, n_sa - 1, dtype=np.uint64)
    values[:8] = [0, 1, (1 << 32) - 1, 1 << 32, (1 << 33) - 1, 5, 1 << 32 | 7, 3]
    head = np.array([7, 1, 2, 3, seq_len, sa_intv, seq_len], dtype=np.uint64)
    (tmp_path / "x.sa").write_bytes(head.tobytes() + values.tobytes())
    idx = BwaIndex(prefix=str(tmp_path / "x"), primary=7, L2=np.zeros(5, np.uint64), seq_len=seq_len, bwt=None)
    idx._load_sa()
    lo, hi = idx.sa.get().astype(np.uint64), idx.sa_hi.get()
    bit = (hi[np.arange(n_sa) >> 5] >> (np.arange(n_sa) & 31).astype(np.uint32)) & 1
    assert np.array_equal(lo[1:] | bit[1:].astype(np.uint64) << np.uint64(32), values)


def test_compact_bwt(tmp_path, small_chunks):
    """The blocks keep their 8 words of symbols and the low halves of their 4 counts; the last one is partial."""
    rng = np.random.default_rng(2)
    n_blocks = 41
    words = rng.integers(0, 1 << 32, (n_blocks, 16), dtype=np.uint64).astype(np.uint32)
    counts = rng.integers(0, 1 << 32, (n_blocks, 4), dtype=np.uint64)
    words[:, :8] = counts.view(np.uint32).reshape(n_blocks, 8)
    body = words.reshape(-1)[: n_blocks * 16 - 5]  # bwa's file ends inside a block
    seq_len = 5000
    head = np.array([3, 1000, 2000, 3000, seq_len], dtype=np.uint64)
    (tmp_path / "x.bwt").write_bytes(head.tobytes() + body.tobytes())
    for ext in ("ann", "amb"):
        (tmp_path / f"x.{ext}").write_text("10 0 11\n" if ext == "ann" else "10 0 0\n")
    idx = BwaIndex.load(tmp_path / "x", sa=False, pac=False)
    assert not idx.wide
    got = idx.bwt.get().reshape(n_blocks, 12)
    assert np.array_equal(got[:, :4], counts.astype(np.uint32))
    assert np.array_equal(got[:-1, 4:], words[:-1, 8:])
    assert np.array_equal(got[-1, 4:7], words[-1, 8:11]) and not got[-1, 7:].any()
