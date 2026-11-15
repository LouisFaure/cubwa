"""Compare the alignments of two SAM/BAM files, record by record.

Records are matched by read name, mate (read 1 or 2), and their rank among
the records of that read and mate of the same kind (primary, supplementary,
secondary), so the file order does not matter. The report gives the share of
records identical in every compared field, then the mismatches per field.
"""

from __future__ import annotations

import argparse
import subprocess
from collections import Counter

FIELDS = ["FLAG", "RNAME", "POS", "MAPQ", "CIGAR", "RNEXT", "PNEXT", "TLEN", "SEQ", "QUAL"]
TAGS = ["NM", "MD", "AS", "XS", "SA", "XA", "MC", "MQ"]


def records(path: str):
    proc = subprocess.Popen(["samtools", "view", path], stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    seen = Counter()
    for line in proc.stdout:
        f = line.rstrip("\n").split("\t")
        flag = int(f[1])
        kind = (flag & 0xC0, flag & 0x900)
        k = (f[0], *kind)
        rank = seen[k]
        seen[k] += 1
        tags = {t[:2]: t[5:] for t in f[11:]}
        yield (f[0], kind, rank), f[1:11], tags
    proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", help="the expected alignments (bwa)")
    p.add_argument("test")
    p.add_argument("--examples", type=int, default=3, help="mismatches to print per field")
    p.add_argument("--ignore", nargs="*", default=[], help="fields or tags to leave out of 'identical'")
    a = p.parse_args()

    ref = {k: (v, t) for k, v, t in records(a.reference)}
    n_test = identical = identical_kept = 0
    missing_in_ref = 0
    diff = Counter()
    examples = {}
    for k, v, t in records(a.test):
        n_test += 1
        r = ref.pop(k, None)
        if r is None:
            missing_in_ref += 1
            continue
        rv, rt = r
        same = same_kept = True
        for name, x, y in zip(FIELDS, rv, v, strict=True):
            if x != y:
                diff[name] += 1
                same = False
                same_kept &= name in a.ignore
                ex = examples.setdefault(name, [])
                if len(ex) < 20:
                    ex.append((k, x, y))
        for tag in TAGS:
            if rt.get(tag) != t.get(tag):
                diff[tag] += 1
                same = False
                same_kept &= tag in a.ignore
                ex = examples.setdefault(tag, [])
                if len(ex) < 20:
                    ex.append((k, rt.get(tag), t.get(tag)))
        identical += same
        identical_kept += same_kept
    n_ref = n_test - missing_in_ref + len(ref)
    print(f"records: reference {n_ref}, test {n_test}")
    print(f"identical: {identical} ({100 * identical / max(n_ref, 1):.4f}% of reference)")
    if a.ignore:
        pct = 100 * identical_kept / max(n_ref, 1)
        print(f"identical leaving out {' '.join(a.ignore)}: {identical_kept} ({pct:.4f}% of reference)")
    print(f"only in reference: {len(ref)}, only in test: {missing_in_ref}")
    for name, n in diff.most_common():
        print(f"  {name:6s} differs in {n} records")
        for k, x, y in examples[name][: a.examples]:
            print(f"         {k}: reference {x!r} test {y!r}")


if __name__ == "__main__":
    main()
