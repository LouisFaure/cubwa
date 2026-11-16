"""The BAM of cubwa holds the records of bwa mem, line for line once viewed as SAM."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from cubwa.mem import mem

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "generated"

pytestmark = pytest.mark.skipif(not (DATA / "bwa_se.sam").exists(), reason="run scripts/make_test_data.sh")


def records(path: Path) -> list[str]:
    out = subprocess.run(["samtools", "view", str(path)], capture_output=True, check=True, text=True)
    return out.stdout.splitlines()


def test_single_end_matches_bwa(tmp_path):
    bam = tmp_path / "se.bam"
    mem(DATA / "ref.fa", DATA / "sim_R1.fq.gz", bam)
    got, want = records(bam), records(DATA / "bwa_se.sam")
    assert len(got) == len(want)
    bad = [i for i, (g, w) in enumerate(zip(got, want, strict=True)) if g != w]
    assert not bad, f"{len(bad)} records differ; first:\n{got[bad[0]]}\n{want[bad[0]]}"
