"""The SA intervals of cubwa match those of bwa mem_collect_intv, read by read."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from cubwa.fastq import read_batches
from cubwa.index import BwaIndex
from cubwa.seeds import collect_intervals

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "generated"
ORACLE = ROOT / "oracle" / "stages"

pytestmark = pytest.mark.skipif(
    not (DATA / "ref.fa.bwt").exists() or not ORACLE.exists(),
    reason="run scripts/make_test_data.sh and tests/oracle/build.sh",
)


def oracle(stage: str, fq: Path) -> np.ndarray:
    out = subprocess.run([str(ORACLE), stage, str(DATA / "ref.fa"), str(fq)], capture_output=True, check=True)
    return np.loadtxt(out.stdout.decode().splitlines(), dtype=np.uint64, ndmin=2).reshape(-1, 6)


@pytest.fixture(scope="module")
def index():
    return BwaIndex.load(DATA / "ref.fa", sa=False, pac=False)


@pytest.mark.parametrize("fq", ["sim_R1.fq.gz", "sim_R2.fq.gz"])
def test_intervals_match_bwa(index, fq):
    want = oracle("intv", DATA / fq)
    got = []
    for batch in read_batches(DATA / fq):
        iv = collect_intervals(index, batch.codes, batch.offsets, batch.lengths)
        cols = [
            iv.read.get().astype(np.uint64) + np.uint64(batch.first_id),
            iv.qbeg.get(),
            iv.qend.get(),
            iv.x0.get(),
            iv.x1.get(),
            iv.x2.get(),
        ]
        got.append(np.column_stack([c.astype(np.uint64) for c in cols]))
    got = np.concatenate(got)
    assert got.shape == want.shape
    bad = np.flatnonzero((got != want).any(axis=1))
    assert bad.size == 0, f"first mismatch at row {bad[0]}: got {got[bad[0]]}, bwa {want[bad[0]]}"
