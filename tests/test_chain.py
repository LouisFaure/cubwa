"""The chains of cubwa match those of bwa mem_chain, seed by seed."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from cubwa.chain import chain_reads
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


def bwa_chains(fq: Path) -> np.ndarray:
    """read, chain, rid, pos, is_alt, frac_rep, seed, rbeg, qbeg, len (score is len)."""
    out = subprocess.run([str(ORACLE), "chain", str(DATA / "ref.fa"), str(fq)], capture_output=True, check=True)
    rows = [ln.split("\t") for ln in out.stdout.decode().splitlines()]
    assert all(r[9] == r[10] for r in rows)
    return np.array(
        [
            [
                int(r[0]),
                int(r[1]),
                int(r[2]),
                int(r[3]),
                int(r[4]),
                float.fromhex(r[5]),
                int(r[6]),
                int(r[7]),
                int(r[8]),
                int(r[9]),
            ]
            for r in rows
        ],
        dtype=np.float64,
    )


def cubwa_chains(index, fq: Path) -> np.ndarray:
    rows = []
    for b in read_batches(fq):
        iv = collect_intervals(index, b.codes, b.offsets, b.lengths)
        ch = chain_reads(index, iv, b.lengths)
        read, start, seed_start = ch.read.get(), ch.start.get(), ch.seed_start.get()
        n_seeds = np.diff(seed_start)
        chain_of_seed = np.repeat(np.arange(len(read)), n_seeds)
        seed_in_chain = np.arange(int(seed_start[-1])) - seed_start[chain_of_seed]
        r = read[chain_of_seed]
        rows.append(
            np.column_stack(
                [
                    r + b.first_id,
                    chain_of_seed - start[r],
                    ch.rid.get()[chain_of_seed],
                    ch.pos.get()[chain_of_seed],
                    ch.is_alt.get()[chain_of_seed],
                    ch.frac_rep.get()[chain_of_seed].astype(np.float64),
                    seed_in_chain,
                    ch.seed_rbeg.get(),
                    ch.seed_qbeg.get(),
                    ch.seed_len.get(),
                ]
            ).astype(np.float64)
        )
    return np.concatenate(rows)


@pytest.fixture(scope="module")
def index():
    return BwaIndex.load(DATA / "ref.fa")


@pytest.mark.parametrize("fq", ["sim_R1.fq.gz", "sim_R2.fq.gz"])
def test_chains_match_bwa(index, fq):
    want = bwa_chains(DATA / fq)
    got = cubwa_chains(index, DATA / fq)
    assert got.shape == want.shape, (got.shape, want.shape)
    bad = np.flatnonzero((got != want).any(axis=1))
    assert bad.size == 0, f"{bad.size} rows differ; first at {bad[0]}: got {got[bad[0]]}, bwa {want[bad[0]]}"
