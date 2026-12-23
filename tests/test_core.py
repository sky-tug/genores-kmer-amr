"""Unit tests for the parts that fail silently if they are wrong.

Run from the package directory:  python -m pytest -q
"""
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bvbrc import assembly_qc, curate_labels, read_fasta, summarize_counts  # noqa: E402
from evaluation import (binary_metrics, jaccard_distances,  # noqa: E402
                        kmer_association, nearest_neighbour_concordance, pcoa)
from kmers import (canonical_codes, count_kmers, decode_kmer,  # noqa: E402
                   reverse_complement, top_variance_columns)

COMP = str.maketrans("ACGT", "TGCA")


def naive_canonical_counts(contigs, k):
    """Obvious, slow reference implementation to check the vectorised one against."""
    c = Counter()
    for s in contigs:
        for i in range(len(s) - k + 1):
            w = s[i:i + k]
            if set(w) <= set("ACGT"):
                c[min(w, w.translate(COMP)[::-1])] += 1
    return c


def test_kmer_counts_match_naive_implementation():
    rng = random.Random(0)
    contigs = ["".join(rng.choice("ACGTN" if j % 97 else "ACGT") for j in range(n))
               for n in (500, 37, 3, 1200)]
    for k in (1, 4, 7):
        fast = count_kmers(contigs, k)
        got = {decode_kmer(c, k): int(v) for c, v in enumerate(fast) if v}
        assert got == dict(naive_canonical_counts(contigs, k))


def test_counts_are_strand_independent():
    rng = random.Random(1)
    s = "".join(rng.choice("ACGT") for _ in range(3000))
    assert np.array_equal(count_kmers([s], 9), count_kmers([reverse_complement(s)], 9))


def test_kmers_do_not_span_contig_boundaries():
    joined = count_kmers(["AAAACCCC"], 4).sum()
    split = count_kmers(["AAAA", "CCCC"], 4).sum()
    assert joined == 5 and split == 2


def test_canonical_code_count():
    for k in (2, 3, 6):
        expected = (4 ** k + 4 ** (k // 2)) // 2 if k % 2 == 0 else 4 ** k // 2
        assert canonical_codes(k).size == expected


def test_feature_selection_uses_only_given_rows():
    X = np.zeros((4, 6), dtype=np.uint16)
    X[:, 0] = [1, 9, 1, 9]     # variable in the training rows
    X[:, 3] = [5, 5, 1, 9]     # variable only in the held-out rows
    cols = top_variance_columns(X, np.array([0, 1]), top=1)
    assert cols.tolist() == [0]


def test_curate_labels_drops_conflicts_and_intermediates():
    rows = [
        {"genome_id": "573.1", "antibiotic": "Meropenem", "resistant_phenotype": "Resistant"},
        {"genome_id": "573.1", "antibiotic": "meropenem", "resistant_phenotype": "Resistant"},
        {"genome_id": "573.2", "antibiotic": "meropenem", "resistant_phenotype": "Resistant"},
        {"genome_id": "573.2", "antibiotic": "meropenem", "resistant_phenotype": "Susceptible"},
        {"genome_id": "573.3", "antibiotic": "meropenem", "resistant_phenotype": "Intermediate"},
        {"genome_id": "573.4", "antibiotic": "meropenem", "resistant_phenotype": "Susceptible"},
        {"genome_id": "573.4", "antibiotic": "meropenem", "resistant_phenotype": "Intermediate"},
    ]
    labels, stats = curate_labels(rows)
    assert {(r["genome_id"], r["label"]) for r in labels} == {("573.1", 1), ("573.4", 0)}
    assert stats["meropenem"] == {"R": 1, "S": 1, "conflict": 1, "other": 1}
    table = summarize_counts(stats, min_per_class=1)
    assert table[0]["eligible"] is True and table[0]["total_binary"] == 2


def test_metrics_and_coverage():
    m = binary_metrics([1, 1, 0, 0, 1], [0.9, 0.2, 0.1, 0.7, math.nan])
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (1, 1, 1, 1)
    assert m["coverage"] == 0.8 and m["n"] == 4
    # pairs (pos, neg): (.9,.1) (.9,.7) (.2,.1) rank correctly, (.2,.7) does not -> 3/4
    assert math.isclose(m["f1"], 0.5) and math.isclose(m["roc_auc"], 0.75)
    assert math.isclose(m["balanced_accuracy"], 0.5)


def test_roc_auc_undefined_for_a_single_class():
    assert math.isnan(binary_metrics([1, 1], [0.9, 0.8])["roc_auc"])


def test_kmer_association_separates_a_perfect_marker():
    y = np.array([1] * 10 + [0] * 10)
    X = np.zeros((20, 2), dtype=np.uint16)
    X[:10, 0] = 3           # present in every resistant genome only
    X[:, 1] = 1             # present everywhere: no association
    canonical = np.array([0, 1])
    rows = kmer_association(X, y, canonical, k=1, codes=[0, 1])
    marker = next(r for r in rows if r["code"] == 0)
    assert marker["frac_resistant"] == 1.0 and marker["frac_susceptible"] == 0.0
    assert marker["q_value"] < 0.001
    assert math.isnan(next(r for r in rows if r["code"] == 1)["p_value"]) is False


def test_jaccard_and_pcoa_recover_two_groups():
    rng = np.random.default_rng(0)
    core = rng.integers(0, 2, size=(1, 200))
    group_a = np.repeat(core, 10, axis=0).copy()
    group_b = np.repeat(1 - core, 10, axis=0).copy()
    X = np.vstack([group_a, group_b]).astype(np.uint16)
    dist = jaccard_distances(X, np.arange(200))
    assert dist.shape == (20, 20)
    assert dist[0, 1] < 0.01 and dist[0, 15] > 0.5
    coords, explained = pcoa(dist)
    assert coords.shape == (20, 2) and explained[0] > 0.5


def test_nearest_neighbour_concordance():
    # four genomes: two tight pairs, each pair sharing a phenotype
    dist = np.array([[0.0, 0.1, 0.9, 0.9],
                     [0.1, 0.0, 0.9, 0.9],
                     [0.9, 0.9, 0.0, 0.1],
                     [0.9, 0.9, 0.1, 0.0]])
    observed, chance = nearest_neighbour_concordance(dist, [1, 1, 0, 0])
    assert observed == 1.0 and math.isclose(chance, 1 / 3)
    # phenotype assigned across the pairs instead: no genome matches its neighbour
    observed, _ = nearest_neighbour_concordance(dist, [1, 0, 1, 0])
    assert observed == 0.0


def test_read_fasta_and_assembly_qc(tmp_path):
    p = tmp_path / "g.fna"
    p.write_text(">c1 description\nACGT\nacgN\n>c2\nGGCC\n")
    contigs = read_fasta(p)
    assert contigs == ["ACGTACGN", "GGCC"]
    qc = assembly_qc(contigs)
    assert qc["length"] == 12 and qc["contigs"] == 2 and qc["n50"] == 8
    assert math.isclose(qc["ambiguous_ratio"], 1 / 12, rel_tol=1e-4)
