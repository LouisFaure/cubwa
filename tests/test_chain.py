"""The chains of cubwa match those of bwa mem_chain, seed by seed."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from cubwa.chain import chain_reads, filter_chains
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


def bwa_chains(fq: Path, stage: str = "chain", ref: Path | None = None) -> np.ndarray:
    """read, chain, rid, pos, is_alt, frac_rep, seed, rbeg, qbeg, len (score is len); flt adds w, kept."""
    ref = ref or DATA / "ref.fa"
    out = subprocess.run([str(ORACLE), stage, str(ref), str(fq)], capture_output=True, check=True)
    rows = [ln.split("\t") for ln in out.stdout.decode().splitlines()]
    assert all(r[9] == r[10] for r in rows)
    return np.array(
        [[float.fromhex(v) if i == 5 else int(v) for i, v in enumerate(r) if i != 10] for r in rows],
        dtype=np.float64,
    ).reshape(-1, 12 if stage == "flt" else 10)


def cubwa_chains(index, fq: Path, flt: bool = False) -> np.ndarray:
    rows = []
    for b in read_batches(fq):
        iv = collect_intervals(index, b.codes, b.offsets, b.lengths)
        ch = chain_reads(index, iv, b.lengths)
        if flt:
            ch = filter_chains(ch, b.lengths)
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
                + ([ch.weight.get()[chain_of_seed], ch.kept.get()[chain_of_seed]] if flt else [])
            ).astype(np.float64)
        )
    return np.concatenate(rows)


@pytest.fixture(scope="module", params=[False, True], ids=["compact", "wide"])
def index(request):
    return BwaIndex.load(DATA / "ref.fa", wide=request.param)


@pytest.mark.parametrize("fq", ["sim_R1.fq.gz", "sim_R2.fq.gz"])
def test_chains_match_bwa(index, fq):
    want = bwa_chains(DATA / fq)
    got = cubwa_chains(index, DATA / fq)
    assert got.shape == want.shape, (got.shape, want.shape)
    bad = np.flatnonzero((got != want).any(axis=1))
    assert bad.size == 0, f"{bad.size} rows differ; first at {bad[0]}: got {got[bad[0]]}, bwa {want[bad[0]]}"


@pytest.mark.parametrize("fq", ["sim_R1.fq.gz", "sim_R2.fq.gz"])
def test_filtered_chains_match_bwa(index, fq):
    want = bwa_chains(DATA / fq, "flt")
    got = cubwa_chains(index, DATA / fq, flt=True)
    assert got.shape == want.shape, (got.shape, want.shape)
    bad = np.flatnonzero((got != want).any(axis=1))
    assert bad.size == 0, f"{bad.size} rows differ; first at {bad[0]}: got {got[bad[0]]}, bwa {want[bad[0]]}"


def test_chains_in_parts(index, monkeypatch):
    """Chaining a batch in parts of a few hundred hits gives the same chains."""
    from cubwa import chain

    want = cubwa_chains(index, DATA / "sim_R1.fq.gz")
    monkeypatch.setattr(chain, "PART_HITS", 300)
    got = cubwa_chains(index, DATA / "sim_R1.fq.gz")
    assert np.array_equal(got, want)
