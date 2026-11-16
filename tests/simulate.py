"""Simulate paired-end reads from a FASTA, with the cases bwa mem treats specially.

Pairs come with substitutions, short indels and a few Ns. A share of the pairs
are chimeric (two loci in one read, for SA tags), have a long indel in the
first read, are unmapped (random sequence), or have a mate on another contig. The output depends only on the seed.
"""

from __future__ import annotations

import argparse
import gzip

import numpy as np

COMP = str.maketrans("ACGTN", "TGCAN")


def read_fasta(path):
    seqs, name, chunks = {}, None, []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(chunks).upper()
                name, chunks = line[1:].split()[0], []
            else:
                chunks.append(line.strip())
    if name:
        seqs[name] = "".join(chunks).upper()
    return seqs


def revcomp(s):
    return s.translate(COMP)[::-1]


def mutate(s, rng, sub=0.005, indel=0.0005, n_rate=0.0005):
    out, i = [], 0
    while i < len(s):
        r = rng.random()
        if r < indel / 2:  # deletion of 1-3 bases
            i += int(rng.integers(1, 4))
            continue
        if r < indel:  # insertion of 1-3 bases
            out.append("".join(rng.choice(list("ACGT"), int(rng.integers(1, 4)))))
        c = s[i]
        r = rng.random()
        if r < n_rate:
            c = "N"
        elif r < n_rate + sub:
            c = rng.choice([b for b in "ACGT" if b != c])
        out.append(c)
        i += 1
    return "".join(out)


def fragment(seqs, names, lengths, rng, size):
    while True:
        k = rng.choice(len(names), p=lengths / lengths.sum())
        s = seqs[names[k]]
        if len(s) <= size:
            continue
        start = int(rng.integers(0, len(s) - size))
        f = s[start : start + size]
        if f.count("N") < size // 10:
            return f if rng.random() < 0.5 else revcomp(f)


def simulate(fasta, n_pairs, read_len, seed):
    seqs = read_fasta(fasta)
    names = list(seqs)
    lengths = np.array([len(seqs[n]) for n in names], dtype=float)
    rng = np.random.default_rng(seed)
    r1s, r2s = [], []
    for i in range(n_pairs):
        kind = rng.random()
        if kind < 0.02:  # unmapped: random sequence
            a = "".join(rng.choice(list("ACGT"), read_len))
            b = "".join(rng.choice(list("ACGT"), read_len))
        elif kind < 0.05:  # mates on unrelated loci (often other contigs)
            a = fragment(seqs, names, lengths, rng, read_len)
            b = fragment(seqs, names, lengths, rng, read_len)
        else:
            size = max(read_len, int(rng.normal(350, 50)))
            f = fragment(seqs, names, lengths, rng, size)
            a, b = f[:read_len], revcomp(f)[:read_len]
            if kind < 0.08:  # chimeric first read: split between two loci
                cut = int(rng.integers(40, read_len - 40))
                a = a[:cut] + fragment(seqs, names, lengths, rng, read_len - cut)
            elif kind < 0.12:  # a long deletion or insertion in the first read (patched regions, CIGAR gaps)
                cut = int(rng.integers(30, read_len - 30))
                if rng.random() < 0.6:
                    a = f[:cut] + f[cut + int(rng.integers(20, 81)) :]
                else:
                    a = f[:cut] + "".join(rng.choice(list("ACGT"), int(rng.integers(10, 31)))) + f[cut:]
        a = mutate(a, rng)[:read_len]
        b = mutate(b, rng)[:read_len]
        r1s.append((f"r{i}", a))
        r2s.append((f"r{i}", b))
    return r1s, r2s


def write_fastq(path, reads, rng):
    with gzip.open(path, "wt", compresslevel=1) as f:
        for name, s in reads:
            q = "".join(chr(33 + int(x)) for x in rng.integers(2, 41, len(s)))
            f.write(f"@{name}\n{s}\n+\n{q}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fasta")
    p.add_argument("prefix")
    p.add_argument("-n", "--pairs", type=int, default=20000)
    p.add_argument("-l", "--length", type=int, default=150)
    p.add_argument("-s", "--seed", type=int, default=1)
    a = p.parse_args()
    r1, r2 = simulate(a.fasta, a.pairs, a.length, a.seed)
    rng = np.random.default_rng(a.seed + 1)
    write_fastq(f"{a.prefix}_R1.fq.gz", r1, rng)
    write_fastq(f"{a.prefix}_R2.fq.gz", r2, rng)


if __name__ == "__main__":
    main()
