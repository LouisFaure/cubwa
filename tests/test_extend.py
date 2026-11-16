"""The alignment regions of cubwa match those of bwa mem_chain2aln, region by region."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from cubwa.chain import chain_reads, filter_chains
from cubwa.extend import extend_chains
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

COLUMNS = ["read", "region", "rb", "re", "qb", "qe", "rid", "score", "truesc", "w", "seedcov", "seedlen0", "frac_rep"]


def bwa_regions(fq: Path, ref: Path | None = None) -> np.ndarray:
    ref = ref or DATA / "ref.fa"
    out = subprocess.run([str(ORACLE), "aln", str(ref), str(fq)], capture_output=True, check=True)
    rows = [ln.split("\t") for ln in out.stdout.decode().splitlines()]
    return np.array([[float.fromhex(v) if i == 12 else int(v) for i, v in enumerate(r)] for r in rows]).reshape(
        -1, len(COLUMNS)
    )


def cubwa_regions(index, fq: Path) -> np.ndarray:
    rows = []
    for b in read_batches(fq):
        iv = collect_intervals(index, b.codes, b.offsets, b.lengths)
        ch = filter_chains(chain_reads(index, iv, b.lengths), b.lengths)
        rg = extend_chains(index, b.codes, b.offsets, b.lengths, ch)
        read = rg.read.get()
        region = np.arange(len(read)) - rg.start.get()[read]
        cols = [read + b.first_id, region] + [getattr(rg, c).get() for c in COLUMNS[2:]]
        rows.append(np.column_stack([c.astype(np.float64) for c in cols]))
    return np.concatenate(rows)


def compare(got, want):
    assert got.shape == want.shape, (got.shape, want.shape)
    bad = np.flatnonzero((got != want).any(axis=1))
    if bad.size:
        cols = [COLUMNS[j] for j in np.flatnonzero(got[bad[0]] != want[bad[0]])]
        raise AssertionError(
            f"{bad.size} regions differ; first at {bad[0]} in {cols}: got {got[bad[0]]}, bwa {want[bad[0]]}"
        )


@pytest.fixture(scope="module")
def index():
    return BwaIndex.load(DATA / "ref.fa")


@pytest.mark.parametrize("fq", ["sim_R1.fq.gz", "sim_R2.fq.gz"])
def test_regions_match_bwa(index, fq):
    compare(cubwa_regions(index, DATA / fq), bwa_regions(DATA / fq))
