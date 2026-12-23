"""Turn the significant k-mers into a sequence you can look up in a catalogue.

The association test says which k-mers track the phenotype. It does not say what
they are. This script does three things:

1. joins the significant k-mers by their overlaps, so consecutive windows of one
   locus become a single seed sequence rather than many separate hits;
2. searches every genome for that seed, on both strands, and reports how many
   resistant and susceptible genomes carry it;
3. writes the seed with its flanking sequence to a FASTA file, which is what you
   paste into NCBI BLAST or CARD's RGI to find out which gene it belongs to.

    python locate_locus.py --data data/kp_meropenem --results results
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from bvbrc import read_fasta
from kmers import reverse_complement


def assemble_seeds(kmers: list[str], k: int) -> list[tuple[str, list[str]]]:
    """Join k-mers that overlap by exactly k-1 bases into longer sequences.

    Both orientations are tried, because a k-mer and its reverse complement are
    the same observation. Only unambiguous chains are extended: where a k-mer has
    two possible successors the chain stops, so the result never invents a join.
    """
    nodes = {s for km in kmers for s in (km, reverse_complement(km))}
    succ = {a: [b for b in nodes if b != a and a[1:] == b[:-1]] for a in nodes}
    pred = {a: [b for b in nodes if b != a and b[1:] == a[:-1]] for a in nodes}

    seen, seeds = set(), []
    for start in sorted(nodes):
        if start in seen or pred[start]:
            continue
        path, node = [start], start
        while len(succ[node]) == 1 and succ[node][0] not in path:
            node = succ[node][0]
            path.append(node)
        seq = path[0] + "".join(p[-1] for p in path[1:])
        if len(path) > 1 and reverse_complement(seq) not in [s for s, _ in seeds]:
            seeds.append((seq, path))
            seen.update(path)
            seen.update(reverse_complement(p) for p in path)
    return sorted(seeds, key=lambda t: -len(t[0]))


def find_all(haystack: str, needle: str) -> list[int]:
    hits, start = [], haystack.find(needle)
    while start != -1:
        hits.append(start)
        start = haystack.find(needle, start + 1)
    return hits


def main():
    ap = argparse.ArgumentParser(description="Locate the associated k-mers in the genomes")
    ap.add_argument("--data", required=True, help="the dataset directory from download_dataset.py")
    ap.add_argument("--results", default="results", help="where top_kmer_association.csv lives")
    ap.add_argument("--q", type=float, default=0.05, help="false discovery rate threshold")
    ap.add_argument("--flank", type=int, default=300, help="bases of context to extract each side")
    ap.add_argument("--examples", type=int, default=5, help="genomes to extract context from")
    ap.add_argument("--out", default=None, help="FASTA to write (default: inside --results)")
    args = ap.parse_args()

    data = Path(args.data)
    results = Path(args.results)
    with (results / "top_kmer_association.csv").open() as f:
        assoc = list(csv.DictReader(f))
    sig = [r for r in assoc if float(r["q_value"]) < args.q]
    if not sig:
        raise SystemExit(f"No k-mer reaches q < {args.q}; nothing to locate.")
    k = len(sig[0]["kmer"])

    seeds = assemble_seeds([r["kmer"] for r in sig], k)
    if not seeds:
        print("No two significant k-mers overlap, so each one stands alone.")
        print("Falling back to the single most significant k-mer as the seed.\n")
        seeds = [(sig[0]["kmer"], [sig[0]["kmer"]])]

    print(f"{len(sig)} k-mers below q = {args.q} -> {len(seeds)} seed sequence(s)\n")
    info = {r["kmer"]: r for r in sig}
    for seq, path in seeds:
        members = [info.get(p) or info.get(reverse_complement(p)) for p in path]
        best = min(members, key=lambda m: float(m["q_value"]))
        print(f"  {seq}  ({len(seq)} bp from {len(path)} k-mers, "
              f"best q = {float(best['q_value']):.1e})")
    seed = seeds[0][0]
    print(f"\nUsing the longest seed: {seed}\n")

    with (data / "dataset.csv").open() as f:
        rows = list(csv.DictReader(f))

    carriers = {1: 0, 0: 0}
    copies = Counter()
    examples, scanned = [], 0
    rc_seed = reverse_complement(seed)
    for row in rows:
        path = data / "genomes" / f"{row['genome_id']}.fna.gz"
        if not path.exists():
            continue
        scanned += 1
        label = int(row["label"])
        found = None
        n_hits = 0
        for contig in read_fasta(path):
            for strand, pattern in (("+", seed), ("-", rc_seed)):
                for pos in find_all(contig, pattern):
                    n_hits += 1
                    if found is None:
                        lo, hi = max(0, pos - args.flank), min(len(contig), pos + len(seed) + args.flank)
                        region = contig[lo:hi]
                        found = (row["genome_id"], label, strand, pos, region)
        if n_hits:
            carriers[label] += 1
            copies[n_hits] += 1
            if label == 1 and len(examples) < args.examples:
                examples.append(found)

    n_r = sum(1 for r in rows if int(r["label"]) == 1)
    n_s = len(rows) - n_r
    print(f"Scanned {scanned} genomes.")
    print(f"  carried by {carriers[1]}/{n_r} resistant genomes "
          f"({carriers[1] / n_r * 100:.0f}%)" if n_r else "")
    print(f"  carried by {carriers[0]}/{n_s} susceptible genomes "
          f"({carriers[0] / n_s * 100:.0f}%)" if n_s else "")
    if copies:
        shown = ", ".join(f"{n} copy/copies in {c} genomes" for n, c in sorted(copies.items())[:5])
        print(f"  copy number: {shown}")

    out = Path(args.out) if args.out else results / "locus_context.fasta"
    with out.open("w") as f:
        for gid, label, strand, pos, region in examples:
            f.write(f">{gid}|{'resistant' if label else 'susceptible'}|strand{strand}|pos{pos}|"
                    f"seed={seed}\n")
            for i in range(0, len(region), 70):
                f.write(region[i:i + 70] + "\n")
    print(f"\nWrote {len(examples)} flanking regions to {out}")
    print("\nNext step — name the gene:")
    print("  1. open https://blast.ncbi.nlm.nih.gov/Blast.cgi (blastn, nucleotide collection)")
    print(f"  2. paste the contents of {out}")
    print("  3. or upload the same file to CARD's RGI at https://card.mcmaster.ca/analyze/rgi")
    print("\nA hit inside a known resistance gene means the model rediscovered it from "
          "the data alone. No hit is also a result: an uncatalogued determinant is "
          "exactly what a catalogue-free method is supposed to be able to find.")


if __name__ == "__main__":
    main()
