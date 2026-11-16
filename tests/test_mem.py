"""The BAM of cubwa holds the records of bwa mem, line for line once viewed as SAM."""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from cubwa.mem import mem

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "generated"

pytestmark = pytest.mark.skipif(not (DATA / "bwa_se.sam").exists(), reason="run scripts/make_test_data.sh")


def records(path: Path) -> list[str]:
    out = subprocess.run(["samtools", "view", str(path)], capture_output=True, check=True, text=True)
    return out.stdout.splitlines()


@pytest.mark.parametrize("small_slots", [False, True], ids=["slots", "overflow"])
def test_single_end_matches_bwa(tmp_path, monkeypatch, small_slots):
    """Also with CIGAR and MD slots so small that most jobs take the overflow pass of reg2aln."""
    from cubwa import output

    if small_slots:
        monkeypatch.setattr(output, "CIG_SLOT", 5)
        monkeypatch.setattr(output, "MD_SLOT", 14)
    bam = tmp_path / "se.bam"
    mem(DATA / "ref.fa", DATA / "sim_R1.fq.gz", bam)
    got, want = records(bam), records(DATA / "bwa_se.sam")
    assert len(got) == len(want)
    bad = [i for i, (g, w) in enumerate(zip(got, want, strict=True)) if g != w]
    assert not bad, f"{len(bad)} records differ; first:\n{got[bad[0]]}\n{want[bad[0]]}"


@pytest.mark.parametrize(
    "slow_rescue, parts", [(False, False), (True, False), (False, True)], ids=["replay", "pe_rescue", "parts"]
)
def test_paired_end_matches_bwa(tmp_path, monkeypatch, slow_rescue, parts):
    """Also with every pair rescued by the fallback kernel (pe_rescue) instead of the replay, and with chaining
    and pairing in parts of a few thousand hits and regions."""
    from cubwa import chain, pe

    monkeypatch.setattr(pe, "FORCE_REDO", slow_rescue)
    if parts:
        monkeypatch.setattr(chain, "PART_HITS", 5000)
        monkeypatch.setattr(pe, "PART_REGIONS", 2000)
    bam = tmp_path / "pe.bam"
    mem(DATA / "ref.fa", DATA / "sim_R1.fq.gz", bam, r2=DATA / "sim_R2.fq.gz")
    got, want = records(bam), records(DATA / "bwa_pe.sam")
    assert len(got) == len(want)
    bad = [i for i, (g, w) in enumerate(zip(got, want, strict=True)) if g != w]
    assert not bad, f"{len(bad)} records differ; first:\n{got[bad[0]]}\n{want[bad[0]]}"


def test_interleaved_pipe_matches_bwa(tmp_path):
    """cubwa mem -p on <(zcat ...): a plain FASTQ pipe of interleaved pairs, as from fasterq-dump --split-spot."""
    want_sam = DATA / "bwa_p.sam"
    if not want_sam.exists():
        pytest.skip("run scripts/make_test_data.sh")
    bam = tmp_path / "p.bam"
    cubwa = Path(sys.executable).with_name("cubwa")
    ref, reads = shlex.quote(str(DATA / "ref.fa")), shlex.quote(str(DATA / "sim_interleaved.fq.gz"))
    cmd = f"{shlex.quote(str(cubwa))} mem -p {ref} <(zcat {reads}) -o {shlex.quote(str(bam))}"
    subprocess.run(["bash", "-c", cmd], check=True)
    got, want = records(bam), records(want_sam)
    assert len(got) == len(want)
    bad = [i for i, (g, w) in enumerate(zip(got, want, strict=True)) if g != w]
    assert not bad, f"{len(bad)} records differ; first:\n{got[bad[0]]}\n{want[bad[0]]}"


def test_cut_stream_fails(tmp_path):
    """A download cut short (a gzip stream without its end) stops cubwa, and its BAM fails samtools quickcheck."""
    bam = tmp_path / "cut.bam"
    cubwa = Path(sys.executable).with_name("cubwa")
    ref, reads = shlex.quote(str(DATA / "ref.fa")), shlex.quote(str(DATA / "sim_R1.fq.gz"))
    cmd = f"{shlex.quote(str(cubwa))} mem {ref} <(head -c 300000 {reads}) -o {shlex.quote(str(bam))}"
    run = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    assert run.returncode != 0
    assert "EOFError" in run.stderr
    assert subprocess.run(["samtools", "quickcheck", str(bam)]).returncode != 0


def test_insert_sizes_match_bwa():
    from cubwa.fastq import read_groups
    from cubwa.index import BwaIndex
    from cubwa.mem import align_regions
    from cubwa.options import MemOptions
    from cubwa.pe import pestat

    oracle = ROOT / "oracle" / "stages"
    out = subprocess.run(
        [str(oracle), "pestat", str(DATA / "ref.fa"), str(DATA / "sim_R1.fq.gz"), str(DATA / "sim_R2.fq.gz")],
        capture_output=True,
        check=True,
        text=True,
    ).stdout.splitlines()
    want = [(int(r[2]), int(r[3]), int(r[4]), float.fromhex(r[5]), float.fromhex(r[6])) for r in map(str.split, out)]
    idx = BwaIndex.load(DATA / "ref.fa")
    got = []
    for b in read_groups(DATA / "sim_R1.fq.gz", DATA / "sim_R2.fq.gz", group_bases=1 << 40):
        pes, _ = pestat(idx, align_regions(idx, b, MemOptions()), b.bwa_batches)
        got += [(int(p["failed"]), int(p["low"]), int(p["high"]), float(p["avg"]), float(p["std"])) for p in pes]
    assert got == want
