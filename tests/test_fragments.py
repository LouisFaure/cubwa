"""Tests for 3-FASTQ barcode matching (10x scATAC / Multiome) and on-the-fly ATAC fragment calling.

Validates cubwa's direct fragments.tsv.gz output byte-for-byte against the reference BAM pipeline:
``cubwa mem`` (with ``CB:Z:``) -> ``samtools sort`` -> ``cubam markdup --barcode-tag CB`` -> ``cubam fragments``.
"""

from __future__ import annotations

import gzip
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cubwa.barcodes import BarcodeMatcher, decode_barcodes, load_whitelist
from cubwa.mem import mem

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "generated"

pytestmark = pytest.mark.skipif(not (DATA / "bwa_pe.sam").exists(), reason="run scripts/make_test_data.sh")

_RC_TABLE = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def _rc(seq: str) -> str:
    return seq.translate(_RC_TABLE)[::-1]


def _read_fastq(path: Path) -> list[tuple[str, str, str]]:
    with gzip.open(path, "rt") as fh:
        lines = fh.read().splitlines()
    return [(lines[i], lines[i + 1], lines[i + 3]) for i in range(0, len(lines), 4)]


def _write_fastq_gz(path: Path, recs: list[tuple[str, str, str]]) -> None:
    with gzip.open(path, "wt") as fh:
        for hdr, seq, qual in recs:
            fh.write(f"{hdr}\n{seq}\n+\n{qual}\n")


def _make_barcodes(n: int, rng: np.random.Generator, length: int = 16) -> list[str]:
    alphabet = np.array(list("ACGT"))
    seen: set[str] = set()
    out: list[str] = []
    while len(out) < n:
        s = "".join(alphabet[rng.integers(0, 4, size=length)])
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


CUBAM_CLI = ROOT.parent.parent / "cubam" / ".venv" / "bin" / "cubam"


def _parse_cigar(cigar: str) -> tuple[int, int, int]:
    """Return (rlen, clip_left, clip_right) from a SAM CIGAR string."""
    rlen = lclip = rclip = 0
    seen = False
    num = 0
    ops = []
    for ch in cigar:
        if ch.isdigit():
            num = num * 10 + int(ch)
        else:
            ops.append((num, ch))
            num = 0
    for length, op in ops:
        if not seen:
            if op in ("S", "H"):
                lclip += length
                continue
            seen = True
        if op in ("M", "D", "N", "=", "X"):
            rlen += length
    for length, op in reversed(ops):
        if op in ("S", "H"):
            rclip += length
        else:
            break
    return rlen, lclip, rclip


def _samtools_reference_fragments(
    bam: Path,
    tmp_path: Path,
    *,
    drop_chroms: tuple[str, ...] = (),
    min_mapq: int = 31,
    require_representative: bool = True,
) -> bytes:
    """Reference pipeline: samtools fixmate -m -> sort -> markdup --barcode-tag CB -> Cell Ranger rules."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    fixed_bam = tmp_path / "fixed.bam"
    sorted_bam = tmp_path / "sorted.bam"
    marked_bam = tmp_path / "marked.bam"
    subprocess.run(["samtools", "fixmate", "-m", str(bam), str(fixed_bam)], check=True)
    subprocess.run(["samtools", "sort", "-o", str(sorted_bam), str(fixed_bam)], check=True)
    subprocess.run(["samtools", "markdup", "--barcode-tag", "CB", str(sorted_bam), str(marked_bam)], check=True)

    hdr = subprocess.run(["samtools", "view", "-H", str(marked_bam)], capture_output=True, text=True, check=True).stdout
    ref_order = {}
    ref_len = {}
    for ln in hdr.splitlines():
        if ln.startswith("@SQ\t"):
            fields = dict(f.split(":", 1) for f in ln.split("\t")[1:])
            ref_order[fields["SN"]] = len(ref_order)
            ref_len[fields["SN"]] = int(fields["LN"])

    sam = subprocess.run(["samtools", "view", str(marked_bam)], capture_output=True, text=True, check=True).stdout
    by_name: dict[str, list[tuple]] = {}
    drop_set = set(drop_chroms)
    for ln in sam.splitlines():
        cols = ln.split("\t")
        flag = int(cols[1])
        if flag & (0x4 | 0x8 | 0x100 | 0x200 | 0x800):
            continue
        if not (flag & 0x1):
            continue
        rname = cols[2]
        if rname in drop_set or cols[6] != "=":
            continue
        mapq = int(cols[4])
        if mapq < min_mapq:
            continue
        cb = next((t[5:] for t in cols[11:] if t.startswith("CB:Z:")), None)
        if cb is None:
            continue
        pos = int(cols[3]) - 1
        rlen, lclip, rclip = _parse_cigar(cols[5])
        rev = (flag & 0x10) != 0
        five = (pos + rlen + rclip) if rev else (pos - lclip)
        by_name.setdefault(cols[0], []).append((rname, pos, rev, five, cb, (flag & 0x400) == 0))

    groups: dict[tuple[int, int, int, str], list[int]] = {}
    for mates in by_name.values():
        if len(mates) != 2:
            continue
        a, b = mates
        if a[0] != b[0] or a[4] != b[4] or a[2] == b[2]:
            continue
        fwd5, rev5 = (b[3], a[3]) if a[2] else (a[3], b[3])
        if fwd5 < 0 or fwd5 > rev5 or abs(a[1] - b[1]) > 5000:
            continue
        start = fwd5 + 4
        end = min(rev5 - 5, ref_len[a[0]])
        if end - start < 1:
            continue
        key = (ref_order[a[0]], start, end, a[4])
        entry = groups.setdefault(key, [0, 0])
        entry[0] += 1
        if a[5]:
            entry[1] += 1

    inv_ref = {v: k for k, v in ref_order.items()}
    out_lines = []
    for (rid, start, end, cb), (cnt, reps) in sorted(groups.items()):
        if require_representative and reps == 0:
            continue
        out_lines.append(f"{inv_ref[rid]}\t{start}\t{end}\t{cb}\t{cnt}\n")
    return "".join(out_lines).encode()


def _cubam_reference_fragments(
    bam: Path,
    tmp_path: Path,
    *,
    drop_chroms: tuple[str, ...] = (),
    min_mapq: int = 31,
    require_representative: bool = True,
) -> bytes | None:
    """Reference GPU pipeline via cubam CLI (when ../cubam/.venv/bin/cubam is available)."""
    if not CUBAM_CLI.exists():
        return None
    tmp_path.mkdir(parents=True, exist_ok=True)
    sorted_bam = tmp_path / "sorted.bam"
    marked_bam = tmp_path / "marked.bam"
    ref_tsv = tmp_path / "cubam_fragments.tsv"
    subprocess.run(["samtools", "sort", "-o", str(sorted_bam), str(bam)], check=True)
    subprocess.run(
        [str(CUBAM_CLI), "markdup", str(sorted_bam), "--barcode-tag", "CB", "-o", str(marked_bam)],
        check=True,
    )
    cmd = [
        str(CUBAM_CLI),
        "fragments",
        str(marked_bam),
        "--barcode-tag",
        "CB",
        "--min-mapq",
        str(min_mapq),
        "-o",
        str(ref_tsv),
    ]
    for c in drop_chroms:
        cmd += ["--drop-chrom", c]
    if not require_representative:
        cmd.append("--no-representative")
    subprocess.run(cmd, check=True)
    return ref_tsv.read_bytes()


def test_fragments_match_cubam_byte_for_byte(tmp_path):
    """End-to-end exact parity with samtools sort -> cubam markdup -> cubam fragments, including PCR duplicates,
    representative quality tie-breaking, and low-MAPQ duplicate competition."""
    r1 = _read_fastq(DATA / "sim_R1.fq.gz")[:2000]
    r2 = _read_fastq(DATA / "sim_R2.fq.gz")[:2000]
    rng = np.random.default_rng(42)
    cells = _make_barcodes(12, rng, length=16)

    # Duplicate 400 pairs with the same barcode (some with altered qualities and mutated bases so MAPQ can differ)
    r1_out, r2_out, bc_out = [], [], []
    for i, (a, b) in enumerate(zip(r1, r2, strict=True)):
        cb = cells[i % len(cells)]
        r1_out.append(a)
        r2_out.append(b)
        bc_out.append((a[0], cb, "I" * len(cb)))
        if i % 5 == 0:
            # Exact PCR duplicate with higher quality
            h1 = f"{a[0]}_dupA"
            h2 = f"{b[0]}_dupA"
            r1_out.append((h1, a[1], "J" * len(a[1])))
            r2_out.append((h2, b[1], "J" * len(b[1])))
            bc_out.append((h1, cb, "I" * len(cb)))
        if i % 11 == 0:
            # Second duplicate with identical quality (tests read-name tie-breaker)
            h1 = f"{a[0]}_dupB"
            h2 = f"{b[0]}_dupB"
            r1_out.append((h1, a[1], a[2]))
            r2_out.append((h2, b[1], b[2]))
            bc_out.append((h1, cb, "I" * len(cb)))

    r1_fq = tmp_path / "R1.fq.gz"
    r2_fq = tmp_path / "R2.fq.gz"
    bc_fq = tmp_path / "BC.fq.gz"
    _write_fastq_gz(r1_fq, r1_out)
    _write_fastq_gz(r2_fq, r2_out)
    _write_fastq_gz(bc_fq, bc_out)

    bam = tmp_path / "out.bam"
    frags_gz = tmp_path / "fragments.tsv.gz"
    stats = mem(
        DATA / "ref.fa",
        r1_fq,
        bam,
        r2=r2_fq,
        barcode_fastq=bc_fq,
        barcode_suffix="-1",
        fragments=frags_gz,
        group_bases=200_000,  # multiple GPU groups to test cross-group dedup
    )
    assert stats is not None and stats.fragments > 0

    # Verify BGZF EOF block + exact content match against cubam pipeline
    from cubam.bgzf import EOF_BLOCK

    raw_gz = frags_gz.read_bytes()
    assert raw_gz.endswith(EOF_BLOCK)
    got = gzip.decompress(raw_gz)
    want_sam = _samtools_reference_fragments(bam, tmp_path / "sam_ref")
    assert got == want_sam
    want_cubam = _cubam_reference_fragments(bam, tmp_path / "cubam_ref")
    if want_cubam is not None:
        assert got == want_cubam

    # Also verify drop_chroms=("chrM",) and plain .tsv output without writing a BAM
    frags_nomt = tmp_path / "fragments_nomt.tsv"
    stats_nomt = mem(
        DATA / "ref.fa",
        r1_fq,
        None,
        r2=r2_fq,
        barcode_fastq=bc_fq,
        barcode_suffix="-1",
        fragments=frags_nomt,
        drop_chroms=("chrM",),
    )
    assert stats_nomt is not None
    want_nomt = _samtools_reference_fragments(bam, tmp_path / "nomt_sam_ref", drop_chroms=("chrM",))
    assert frags_nomt.read_bytes() == want_nomt
    want_nomt_cubam = _cubam_reference_fragments(bam, tmp_path / "nomt_cubam_ref", drop_chroms=("chrM",))
    if want_nomt_cubam is not None:
        assert frags_nomt.read_bytes() == want_nomt_cubam
    assert b"chrM\t" not in frags_nomt.read_bytes()


def test_barcode_rc_and_multiome_offset_autodetect(tmp_path):
    """Auto-detects both reverse-complement orientation and 24 bp Multiome ATAC R2 spacer offset."""
    r1 = _read_fastq(DATA / "sim_R1.fq.gz")[:600]
    r2 = _read_fastq(DATA / "sim_R2.fq.gz")[:600]
    rng = np.random.default_rng(7)
    wl_barcodes = _make_barcodes(200, rng, length=16)
    wl_path = tmp_path / "whitelist.txt.gz"
    with gzip.open(wl_path, "wt") as fh:
        fh.write("\n".join(wl_barcodes) + "\n")

    # Clean 16 bp forward baseline
    bc_fwd = [(a[0], wl_barcodes[i % 10], "I" * 16) for i, a in enumerate(r1)]
    # 24 bp Multiome ATAC R2: 8 bp spacer + 16 bp reverse-complemented barcode
    spacer = "GCGATCAG"
    bc_multiome = [(a[0], spacer + _rc(wl_barcodes[i % 10]), "I" * 24) for i, a in enumerate(r1)]

    r1_fq, r2_fq = tmp_path / "R1.fq.gz", tmp_path / "R2.fq.gz"
    bc_fwd_fq, bc_mo_fq = tmp_path / "BC_fwd.fq.gz", tmp_path / "BC_mo.fq.gz"
    _write_fastq_gz(r1_fq, r1)
    _write_fastq_gz(r2_fq, r2)
    _write_fastq_gz(bc_fwd_fq, bc_fwd)
    _write_fastq_gz(bc_mo_fq, bc_multiome)

    f_fwd = tmp_path / "fwd.tsv"
    f_mo = tmp_path / "mo.tsv"
    s_fwd = mem(
        DATA / "ref.fa", r1_fq, None, r2=r2_fq, barcode_fastq=bc_fwd_fq, barcode_whitelist=wl_path, fragments=f_fwd
    )
    s_mo = mem(
        DATA / "ref.fa", r1_fq, None, r2=r2_fq, barcode_fastq=bc_mo_fq, barcode_whitelist=wl_path, fragments=f_mo
    )

    assert s_fwd.barcodes["rc"] is False and s_fwd.barcodes["offset"] == 0
    assert s_mo.barcodes["rc"] is True and s_mo.barcodes["offset"] == 8
    assert f_mo.read_bytes() == f_fwd.read_bytes()


def test_cross_group_1mm_and_posterior_resolution(tmp_path):
    """1-mismatch and multi-1MM barcodes in group 1 resolve using exact counts accumulated across later groups."""
    r1 = _read_fastq(DATA / "sim_R1.fq.gz")[:300]
    r2 = _read_fastq(DATA / "sim_R2.fq.gz")[:300]

    # Craft 3 whitelist barcodes:
    #   wl[0] = AAAAAAAAAAAAAAAA (high count in group 2 -> 150 exact reads)
    #   wl[1] = CAAAAAAAAAAAAAAA (low count -> 1 exact read; 1MM neighbor of GAAAAAAAAAAAAAAA along with wl[0])
    #   wl[2] = TTTTTTTTTTTTTTTT (unique exact count -> 10 reads; 1MM neighbor of ATTTTTTTTTTTTTTT only)
    #   wl[3] = GGGGGGGGGGGGGGGG (0 exact reads -> 1MM neighbor CGGGGGGGGGGGGGGG must NOT be rescued)
    wl = [
        "AAAAAAAAAAAAAAAA",
        "CAAAAAAAAAAAAAAA",
        "TTTTTTTTTTTTTTTT",
        "GGGGGGGGGGGGGGGG",
        "ACACACACACACACAC",
        "TCACACACACACACAC",
    ]
    wl_path = tmp_path / "wl.txt"
    wl_path.write_text("\n".join(wl) + "\n")

    bc_recs = []
    # Put 1MM test reads at the very start (group 1), and their exact-match support later (group 2+)
    for i, a in enumerate(r1):
        if i == 0:
            # Multi-1MM: GAAA... is 1MM from wl[0] (150 exact) and wl[1] (1 exact) -> posterior > 0.975 -> wl[0]
            seq, qual = "GAAAAAAAAAAAAAAA", "I" * 16
        elif i == 1:
            # Single-1MM: ATTT... -> only 1MM from wl[2] (10 exact, all in later group) -> rescued to wl[2]
            seq, qual = "ATTTTTTTTTTTTTTT", "I" * 16
        elif i == 2:
            # Single-N: NTTT... -> only 1 match in wl (wl[2]) -> rescued to wl[2]
            seq, qual = "NTTTTTTTTTTTTTTT", "I" * 16
        elif i == 3:
            # Single-1MM to zero-count barcode wl[3] -> must be dropped
            seq, qual = "CGGGGGGGGGGGGGGG", "I" * 16
        elif i == 4:
            # Ambiguous multi-1MM: GCAC... is 1MM from wl[4] (5 exact) and wl[5] (5 exact) -> 0.5 < 0.975 -> dropped
            seq, qual = "GCACACACACACACAC", "I" * 16
        elif 5 <= i < 10:
            seq, qual = wl[4], "I" * 16
        elif 10 <= i < 15:
            seq, qual = wl[5], "I" * 16
        elif i == 15:
            seq, qual = wl[1], "I" * 16
        elif 16 <= i < 26:
            seq, qual = wl[2], "I" * 16
        elif 26 <= i < 176:
            seq, qual = wl[0], "I" * 16
        else:
            seq, qual = "CCGGTTAACCAATTGG", "I" * 16  # not in whitelist -> dropped
        bc_recs.append((a[0], seq, qual))

    r1_fq, r2_fq, bc_fq = tmp_path / "R1.fq.gz", tmp_path / "R2.fq.gz", tmp_path / "BC.fq.gz"
    _write_fastq_gz(r1_fq, r1)
    _write_fastq_gz(r2_fq, r2)
    _write_fastq_gz(bc_fq, bc_recs)

    # Tiny group_bases (~1500 bp -> ~5 pairs/group) so reads 0..4 are in group 1 and exact counts arrive in later groups
    frag_path = tmp_path / "frags.tsv"
    stats = mem(
        DATA / "ref.fa",
        r1_fq,
        None,
        r2=r2_fq,
        barcode_fastq=bc_fq,
        barcode_whitelist=wl_path,
        barcode_rc=False,
        fragments=frag_path,
        group_bases=2000,
    )
    assert stats.barcodes["exact"] == 171
    assert stats.barcodes["one_mm"] == 3  # i=1, 2, 3
    assert stats.barcodes["multi_mm"] == 2  # i=0, 4
    lines = frag_path.read_text().splitlines()
    emitted_bcs = {ln.split("\t")[3] for ln in lines}
    assert wl[3] not in emitted_bcs  # zero-count barcode never rescued
    assert "CCGGTTAACCAATTGG" not in emitted_bcs

    # Verify against a ground-truth run where the rescued reads already carry their corrected barcodes
    truth_bc = list(bc_recs)
    truth_bc[0] = (r1[0][0], wl[0], "I" * 16)
    truth_bc[1] = (r1[1][0], wl[2], "I" * 16)
    truth_bc[2] = (r1[2][0], wl[2], "I" * 16)
    truth_bc[3] = (r1[3][0], "NNNNNNNNNNNNNNNN", "I" * 16)
    truth_bc[4] = (r1[4][0], "NNNNNNNNNNNNNNNN", "I" * 16)
    truth_fq = tmp_path / "BC_truth.fq.gz"
    _write_fastq_gz(truth_fq, truth_bc)
    truth_path = tmp_path / "truth.tsv"
    mem(
        DATA / "ref.fa",
        r1_fq,
        None,
        r2=r2_fq,
        barcode_fastq=truth_fq,
        barcode_whitelist=wl_path,
        barcode_rc=False,
        fragments=truth_path,
        group_bases=100_000,
    )
    assert frag_path.read_bytes() == truth_path.read_bytes()


def test_cli_fragments_without_bam_and_errors(tmp_path):
    """CLI works with --fragments alone (no -o) and validates invalid flag combinations."""
    r1 = _read_fastq(DATA / "sim_R1.fq.gz")[:200]
    r2 = _read_fastq(DATA / "sim_R2.fq.gz")[:200]
    bc = [(a[0], "ACGTACGTACGTACGT", "I" * 16) for a in r1]
    r1_fq, r2_fq, bc_fq = tmp_path / "R1.fq.gz", tmp_path / "R2.fq.gz", tmp_path / "BC.fq.gz"
    _write_fastq_gz(r1_fq, r1)
    _write_fastq_gz(r2_fq, r2)
    _write_fastq_gz(bc_fq, bc)

    cubwa = str(Path(sys.executable).with_name("cubwa"))
    out_gz = tmp_path / "cli_frags.tsv.gz"
    subprocess.run(
        [
            cubwa,
            "mem",
            str(DATA / "ref.fa"),
            str(r1_fq),
            str(r2_fq),
            "--barcode-fastq",
            str(bc_fq),
            "--fragments",
            str(out_gz),
            "--drop-chroms",
            "chrM",
        ],
        check=True,
    )
    assert out_gz.exists()
    lines = gzip.decompress(out_gz.read_bytes()).decode().splitlines()
    assert len(lines) > 0
    assert all(len(ln.split("\t")) == 5 for ln in lines)
    assert all(ln.split("\t")[3] == "ACGTACGTACGTACGT" for ln in lines)
    assert all(ln.split("\t")[0] != "chrM" for ln in lines)

    # Error: neither -o nor --fragments
    bad = subprocess.run([cubwa, "mem", str(DATA / "ref.fa"), str(r1_fq)], capture_output=True, text=True)
    assert bad.returncode != 0
    # Error: --fragments without --barcode-fastq
    bad2 = subprocess.run(
        [cubwa, "mem", str(DATA / "ref.fa"), str(r1_fq), str(r2_fq), "--fragments", str(out_gz)],
        capture_output=True,
        text=True,
    )
    assert bad2.returncode != 0


def test_whitelist_roundtrip_and_mismatched_bc_count(tmp_path):
    """Whitelist loading/decoding roundtrip and error on mismatched barcode FASTQ length."""
    wl_path = tmp_path / "wl.txt"
    wl_path.write_text("TTTTCCCCAAAAGGGG\nAAAACCCCGGGGTTTT\nAAAACCCCGGGGTTTT\n")
    vals, length = load_whitelist(wl_path)
    assert length == 16
    assert decode_barcodes(vals, length, suffix="-1") == ["AAAACCCCGGGGTTTT-1", "TTTTCCCCAAAAGGGG-1"]

    r1 = _read_fastq(DATA / "sim_R1.fq.gz")[:40]
    r2 = _read_fastq(DATA / "sim_R2.fq.gz")[:40]
    bc_short = [(a[0], "ACGTACGTACGTACGT", "I" * 16) for a in r1[:30]]
    r1_fq, r2_fq, bc_fq = tmp_path / "R1.fq.gz", tmp_path / "R2.fq.gz", tmp_path / "BC.fq.gz"
    _write_fastq_gz(r1_fq, r1)
    _write_fastq_gz(r2_fq, r2)
    _write_fastq_gz(bc_fq, bc_short)
    with pytest.raises(ValueError, match="different numbers of reads"):
        mem(DATA / "ref.fa", r1_fq, None, r2=r2_fq, barcode_fastq=bc_fq, fragments=tmp_path / "f.tsv")
    # Ensure BarcodeMatcher validates empty whitelist
    empty_wl = tmp_path / "empty.txt"
    empty_wl.write_text("")
    with pytest.raises(ValueError, match="empty"):
        BarcodeMatcher(empty_wl)


def test_require_representative_and_empty_output(tmp_path):
    """When a higher-quality duplicate fails MAPQ, require_representative drops the group (matching cubam)."""
    r1 = _read_fastq(DATA / "sim_R1.fq.gz")[:400]
    r2 = _read_fastq(DATA / "sim_R2.fq.gz")[:400]

    # For every pair, create a duplicate with higher base quality ('J') and mutated middle bases so MAPQ drops
    # while keeping identical unclipped 5' coordinates, then compare require_representative=True vs False.
    mut_table = str.maketrans("ACGT", "TGCA")
    r1_out, r2_out, bc_out = [], [], []
    cb = "ACGTACGTACGTACGT"
    for a, b in zip(r1, r2, strict=True):
        r1_out.append(a)
        r2_out.append(b)
        bc_out.append((a[0], cb, "I" * 16))
        mid1 = a[1][:30] + a[1][30:55].translate(mut_table) + a[1][55:]
        r1_out.append((f"{a[0]}_hiq_lowmq", mid1, "J" * len(a[1])))
        r2_out.append((f"{b[0]}_hiq_lowmq", b[1], "J" * len(b[1])))
        bc_out.append((f"{a[0]}_hiq_lowmq", cb, "I" * 16))

    r1_fq, r2_fq, bc_fq = tmp_path / "R1.fq.gz", tmp_path / "R2.fq.gz", tmp_path / "BC.fq.gz"
    _write_fastq_gz(r1_fq, r1_out)
    _write_fastq_gz(r2_fq, r2_out)
    _write_fastq_gz(bc_fq, bc_out)

    bam = tmp_path / "rep.bam"
    f_rep = tmp_path / "with_rep.tsv"
    f_norep = tmp_path / "no_rep.tsv"
    s_rep = mem(
        DATA / "ref.fa",
        r1_fq,
        bam,
        r2=r2_fq,
        barcode_fastq=bc_fq,
        fragments=f_rep,
        frag_min_mapq=60,
        frag_require_representative=True,
    )
    s_norep = mem(
        DATA / "ref.fa",
        r1_fq,
        None,
        r2=r2_fq,
        barcode_fastq=bc_fq,
        fragments=f_norep,
        frag_min_mapq=60,
        frag_require_representative=False,
    )
    assert s_rep is not None and s_norep is not None
    assert f_rep.read_bytes() == _samtools_reference_fragments(
        bam, tmp_path / "sam_rep", min_mapq=60, require_representative=True
    )
    assert f_norep.read_bytes() == _samtools_reference_fragments(
        bam, tmp_path / "sam_norep", min_mapq=60, require_representative=False
    )

    # Empty output (no contigs kept) still writes a valid BGZF file with EOF block
    from cubam.bgzf import EOF_BLOCK

    empty_gz = tmp_path / "empty.tsv.gz"
    s_empty = mem(
        DATA / "ref.fa",
        r1_fq,
        None,
        r2=r2_fq,
        barcode_fastq=bc_fq,
        fragments=empty_gz,
        keep_chroms=["nonexistent_contig"],
    )
    assert s_empty is not None and s_empty.fragments == 0
    assert empty_gz.read_bytes() == EOF_BLOCK
