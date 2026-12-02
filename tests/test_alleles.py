"""Tests for on-the-fly ``cellsnp-lite`` 1.2.3 allele counting (per-cell scATAC and bulk).

Validates cubwa's direct ``cellSNP.base.vcf``, ``cellSNP.samples.tsv``, and ``AD``/``DP``/``OTH`` matrices
byte-for-byte against ``samtools sort`` -> ``cubam markdup --barcode-tag CB`` -> ``cubam cellsnp --UMItag None``.
"""

from __future__ import annotations

import gzip
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cubwa import alleles
from cubwa.mem import mem

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "generated"
CUBAM_CLI = ROOT.parent.parent / "cubam" / ".venv" / "bin" / "cubam"
SNP_FILES = (
    "cellSNP.base.vcf",
    "cellSNP.samples.tsv",
    "cellSNP.tag.AD.mtx",
    "cellSNP.tag.DP.mtx",
    "cellSNP.tag.OTH.mtx",
)

pytestmark = pytest.mark.skipif(not (DATA / "bwa_pe.sam").exists(), reason="run scripts/make_test_data.sh")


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


def _build_vcf_from_sam(sam_path: Path, vcf_path: Path, max_sites: int = 250) -> None:
    """Build a diverse VCF hitting real aligned positions from bwa_pe.sam (with chr toggle, '.' ALT,
    multiallelic/indel sites to skip, and out-of-range positions)."""
    seen: set[tuple[str, int]] = set()
    sites: list[tuple[str, int, str, str]] = []
    alts = {"A": "G", "C": "T", "G": "A", "T": "C"}
    with open(sam_path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("@"):
                continue
            cols = ln.split("\t")
            flag = int(cols[1])
            if flag & (0x4 | 0x100 | 0x800):
                continue
            rname = cols[2]
            pos = int(cols[3])  # 1-based
            seq = cols[9]
            if len(seq) < 50:
                continue
            for delta in (10, 35, 60):
                p = pos + delta
                if (rname, p) in seen:
                    continue
                seen.add((rname, p))
                ref_b = seq[min(delta, len(seq) - 1)]
                if ref_b not in alts:
                    ref_b = "A"
                chrom = rname[3:] if (len(sites) % 7 == 0 and rname.startswith("chr")) else rname
                alt_b = "." if (len(sites) % 5 == 0) else alts[ref_b]
                sites.append((chrom, p, ref_b, alt_b))
                if len(sites) >= max_sites:
                    break
            if len(sites) >= max_sites:
                break

    lines = ["##fileformat=VCFv4.2", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"]
    for chrom, p, ref_b, alt_b in sites:
        lines.append(f"{chrom}\t{p}\t.\t{ref_b}\t{alt_b}\t.\tPASS\t.")
    # Add edge-case sites that cellsnp-lite must skip: indel, multiallelic, unknown contig, past contig end
    lines.append("chr22s\t500\t.\tAT\tA\t.\tPASS\t.")
    lines.append("chr22s\t600\t.\tA\tC,G\t.\tPASS\t.")
    lines.append("chrUnknown\t100\t.\tA\tG\t.\tPASS\t.")
    lines.append("chrM\t999999\t.\tA\tG\t.\tPASS\t.")
    with gzip.open(vcf_path, "wt") as fh:
        fh.write("\n".join(lines) + "\n")


def _cubam_cellsnp_reference(
    bam: Path,
    vcf: Path,
    barcodes_file: Path,
    tmp_path: Path,
    *,
    min_count: int = 2,
    min_maf: float = 0.0,
    min_mapq: int = 20,
    min_len: int = 30,
    dedup: bool = True,
) -> Path | None:
    if not CUBAM_CLI.exists():
        return None
    tmp_path.mkdir(parents=True, exist_ok=True)
    sorted_bam = tmp_path / "sorted.bam"
    target_bam = tmp_path / "marked.bam" if dedup else sorted_bam
    out_dir = tmp_path / "cubam_snp"
    subprocess.run(["samtools", "sort", "-o", str(sorted_bam), str(bam)], check=True)
    if dedup:
        subprocess.run(
            [str(CUBAM_CLI), "markdup", str(sorted_bam), "--barcode-tag", "CB", "-o", str(target_bam)],
            check=True,
        )
    cmd = [
        str(CUBAM_CLI),
        "cellsnp",
        "-s",
        str(target_bam),
        "-b",
        str(barcodes_file),
        "-R",
        str(vcf),
        "-O",
        str(out_dir),
        "--cellTAG",
        "CB",
        "--UMItag",
        "None",
        "--minCOUNT",
        str(min_count),
        "--minMAF",
        str(min_maf),
        "--minMAPQ",
        str(min_mapq),
        "--minLEN",
        str(min_len),
    ]
    if not dedup:
        cmd += ["--exclFLAG", str(0x4 | 0x100 | 0x200)]
    subprocess.run(cmd, check=True)
    return out_dir


def test_cellsnp_matches_cubam_byte_for_byte(tmp_path, monkeypatch):
    """Exact byte-for-byte parity with cubam markdup + cubam cellsnp across all 5 files, with PCR duplicates,
    non-alphabetical barcode list, site-slice chunking, and combined BAM + fragments + cellsnp in one pass."""
    r1 = _read_fastq(DATA / "sim_R1.fq.gz")[:2500]
    r2 = _read_fastq(DATA / "sim_R2.fq.gz")[:2500]
    rng = np.random.default_rng(123)
    cells = _make_barcodes(10, rng, length=16)

    # Inject PCR duplicates (higher quality, plus same-quality read-name ties) and an unlisted cell
    mut = str.maketrans("ACGT", "TGCA")
    r1_out, r2_out, bc_out = [], [], []
    for i, (a, b) in enumerate(zip(r1, r2, strict=True)):
        cb = cells[i % len(cells)]
        r1_out.append(a)
        r2_out.append(b)
        bc_out.append((a[0], cb, "I" * 16))
        if i % 4 == 0:
            # Exact PCR duplicate with higher quality (wins markdup)
            r1_out.append((f"{a[0]}_dup1", a[1], "J" * len(a[1])))
            r2_out.append((f"{b[0]}_dup1", b[1], "J" * len(b[1])))
            bc_out.append((f"{a[0]}_dup1", cb, "I" * 16))
        if i % 9 == 0:
            # Duplicate carrying a single-base ALT substitution in read 1 with higher quality
            pos = 35 if len(a[1]) > 40 else 10
            alt_seq = a[1][:pos] + a[1][pos].translate(mut) + a[1][pos + 1 :]
            r1_out.append((f"{a[0]}_dupAlt", alt_seq, "K" * len(a[1])))
            r2_out.append((f"{b[0]}_dupAlt", b[1], "K" * len(b[1])))
            bc_out.append((f"{a[0]}_dupAlt", cb, "I" * 16))

    r1_fq, r2_fq, bc_fq = tmp_path / "R1.fq.gz", tmp_path / "R2.fq.gz", tmp_path / "BC.fq.gz"
    _write_fastq_gz(r1_fq, r1_out)
    _write_fastq_gz(r2_fq, r2_out)
    _write_fastq_gz(bc_fq, bc_out)

    vcf = tmp_path / "sites.vcf.gz"
    _build_vcf_from_sam(DATA / "bwa_pe.sam", vcf, max_sites=300)

    # Keep 8 of 10 cells in a specific non-alphabetical order (with -1 suffix)
    listed = [f"{c}-1" for c in cells[1:9]]
    bc_list_path = tmp_path / "barcodes.tsv"
    bc_list_path.write_text("\n".join(listed) + "\n")

    # Force multi-slice site chunking to exercise bounded-VRAM slicing too
    monkeypatch.setattr(alleles, "SITE_SLICE_ROWS", 150)

    bam = tmp_path / "out.bam"
    frags_gz = tmp_path / "frags.tsv.gz"
    snp_dir = tmp_path / "cubwa_snp"
    res = mem(
        DATA / "ref.fa",
        r1_fq,
        bam,
        r2=r2_fq,
        barcode_fastq=bc_fq,
        barcode_suffix="-1",
        fragments=frags_gz,
        snp_sites=vcf,
        snp_out=snp_dir,
        snp_barcodes=bc_list_path,
        snp_min_count=2,
        snp_min_maf=0.0,
        group_bases=250_000,
    )
    assert isinstance(res, tuple) and len(res) == 2
    frag_stats, snp_stats = res
    assert frag_stats.fragments > 0
    assert snp_stats.sites_kept > 0
    assert snp_stats.sites_skipped == 2  # indel + multiallelic
    assert snp_stats.cells == len(listed)

    ref_dir = _cubam_cellsnp_reference(bam, vcf, bc_list_path, tmp_path / "ref_dedup", min_count=2, dedup=True)
    if ref_dir is not None:
        for fname in SNP_FILES:
            assert (snp_dir / fname).read_bytes() == (ref_dir / fname).read_bytes(), f"mismatch in {fname}"

    # Also verify snp_dedup=False matches cubam cellsnp without markdup
    snp_nodup_dir = tmp_path / "cubwa_snp_nodup"
    mem(
        DATA / "ref.fa",
        r1_fq,
        None,
        r2=r2_fq,
        barcode_fastq=bc_fq,
        barcode_suffix="-1",
        snp_sites=vcf,
        snp_out=snp_nodup_dir,
        snp_barcodes=bc_list_path,
        snp_min_count=2,
        snp_dedup=False,
    )
    ref_nodup = _cubam_cellsnp_reference(bam, vcf, bc_list_path, tmp_path / "ref_nodup", min_count=2, dedup=False)
    if ref_nodup is not None:
        for fname in SNP_FILES:
            assert (snp_nodup_dir / fname).read_bytes() == (ref_nodup / fname).read_bytes(), f"nodup mismatch: {fname}"
    # Dedup must produce strictly lower depth than no-dedup because we injected PCR duplicates
    dp_dedup = sum(int(x.split("\t")[2]) for x in (snp_dir / "cellSNP.tag.DP.mtx").read_text().splitlines()[3:])
    dp_nodup = sum(int(x.split("\t")[2]) for x in (snp_nodup_dir / "cellSNP.tag.DP.mtx").read_text().splitlines()[3:])
    assert dp_dedup < dp_nodup


def test_cellsnp_bulk_and_se_and_cli(tmp_path):
    """Bulk mode (no --barcode-fastq) for paired-end and single-end, plus CLI without -o."""
    r1 = _read_fastq(DATA / "sim_R1.fq.gz")[:800]
    r2 = _read_fastq(DATA / "sim_R2.fq.gz")[:800]
    # Duplicate first 200 pairs so dedup vs no-dedup differs
    r1_fq, r2_fq = tmp_path / "R1.fq.gz", tmp_path / "R2.fq.gz"
    _write_fastq_gz(r1_fq, r1 + [(f"{a[0]}_d", a[1], "J" * len(a[1])) for a in r1[:200]])
    _write_fastq_gz(r2_fq, r2 + [(f"{b[0]}_d", b[1], "J" * len(b[1])) for b in r2[:200]])

    vcf = tmp_path / "sites.vcf.gz"
    _build_vcf_from_sam(DATA / "bwa_pe.sam", vcf, max_sites=200)

    cubwa = str(Path(sys.executable).with_name("cubwa"))
    bulk_dir = tmp_path / "bulk_pe"
    subprocess.run(
        [
            cubwa,
            "mem",
            "-R",
            r"@RG\tID:r1\tSM:tumor1",
            str(DATA / "ref.fa"),
            str(r1_fq),
            str(r2_fq),
            "--snp-sites",
            str(vcf),
            "--snp-out",
            str(bulk_dir),
            "--snp-min-count",
            "1",
        ],
        check=True,
    )
    assert (bulk_dir / "cellSNP.samples.tsv").read_text() == "tumor1\n"
    vcf_lines = [ln for ln in (bulk_dir / "cellSNP.base.vcf").read_text().splitlines() if not ln.startswith("#")]
    assert len(vcf_lines) > 0

    # Single-end bulk mode
    se_dir = tmp_path / "bulk_se"
    st_se = mem(DATA / "ref.fa", r1_fq, None, snp_sites=vcf, snp_out=se_dir, snp_min_count=1)
    assert st_se is not None and st_se.cells == 1 and st_se.sites_kept > 0
    assert (se_dir / "cellSNP.samples.tsv").read_text() == "sample\n"

    # CLI validation errors
    bad1 = subprocess.run(
        [cubwa, "mem", str(DATA / "ref.fa"), str(r1_fq), "--snp-sites", str(vcf)], capture_output=True, text=True
    )
    assert bad1.returncode != 0
    bad2 = subprocess.run(
        [
            cubwa,
            "mem",
            str(DATA / "ref.fa"),
            str(r1_fq),
            "--snp-sites",
            str(vcf),
            "--snp-out",
            str(tmp_path / "bad"),
            "--snp-barcodes",
            str(vcf),
        ],
        capture_output=True,
        text=True,
    )
    assert bad2.returncode != 0


def test_cellsnp_auto_barcodes_and_empty_sites(tmp_path):
    """Omitting --snp-barcodes emits sorted barcodes seen at sites; 0-hit VCF writes valid empty files."""
    r1 = _read_fastq(DATA / "sim_R1.fq.gz")[:400]
    r2 = _read_fastq(DATA / "sim_R2.fq.gz")[:400]
    wl = ["TTTTTTTTTTTTTTTT", "AAAAAAAAAAAAAAAA", "CCCCCCCCCCCCCCCC"]
    wl_path = tmp_path / "wl.txt"
    wl_path.write_text("\n".join(wl) + "\n")
    # Include 1MM reads of wl[0] and wl[1]
    bc_recs = [(a[0], "ATTTTTTTTTTTTTTT" if i == 0 else wl[i % 2], "I" * 16) for i, a in enumerate(r1)]
    r1_fq, r2_fq, bc_fq = tmp_path / "R1.fq.gz", tmp_path / "R2.fq.gz", tmp_path / "BC.fq.gz"
    _write_fastq_gz(r1_fq, r1)
    _write_fastq_gz(r2_fq, r2)
    _write_fastq_gz(bc_fq, bc_recs)

    vcf = tmp_path / "sites.vcf.gz"
    _build_vcf_from_sam(DATA / "bwa_pe.sam", vcf, max_sites=200)

    out_dir = tmp_path / "auto_bc"
    st = mem(
        DATA / "ref.fa",
        r1_fq,
        None,
        r2=r2_fq,
        barcode_fastq=bc_fq,
        barcode_whitelist=wl_path,
        barcode_rc=False,
        snp_sites=vcf,
        snp_out=out_dir,
        snp_min_count=1,
    )
    assert st is not None and st.sites_kept > 0
    # Barcodes sorted alphabetically, excluding unseen wl[2]
    assert (out_dir / "cellSNP.samples.tsv").read_text().splitlines() == ["AAAAAAAAAAAAAAAA", "TTTTTTTTTTTTTTTT"]

    # Empty VCF (only off-contig site) writes valid empty outputs
    empty_vcf = tmp_path / "empty.vcf"
    empty_vcf.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchrNope\t10\t.\tA\tG\t.\tPASS\t.\n")
    empty_dir = tmp_path / "empty_out"
    st_e = mem(DATA / "ref.fa", r1_fq, None, r2=r2_fq, snp_sites=empty_vcf, snp_out=empty_dir, snp_min_count=1)
    assert st_e is not None and st_e.sites_kept == 0
    for fname in SNP_FILES:
        assert (empty_dir / fname).exists()
