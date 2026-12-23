"""Canonical k-mer counting.

DNA is double stranded, so a k-mer and its reverse complement are the same
observation. Counting *canonical* k-mers (the lexicographically smaller of the
two codes) makes the representation independent of the strand an assembler
happened to output, and halves the feature space.
"""
from __future__ import annotations

import numpy as np

# Base -> 2-bit code. Anything else (N, IUPAC ambiguity codes) maps to 4 and is skipped.
_LUT = np.full(256, 4, dtype=np.uint8)
for _b, _v in zip(b"ACGT", range(4)):
    _LUT[_b] = _v
    _LUT[_b + 32] = _v  # lower case


def canonical_codes(k: int) -> np.ndarray:
    """Sorted array of all canonical k-mer codes (code <= reverse-complement code)."""
    codes = np.arange(4 ** k, dtype=np.int64)
    rc = np.zeros_like(codes)
    tmp = codes.copy()
    for _ in range(k):
        rc = (rc << 2) | (3 - (tmp & 3))
        tmp >>= 2
    return codes[codes <= rc]


def count_kmers(contigs: list[str], k: int) -> np.ndarray:
    """Canonical k-mer counts over all contigs, indexed by raw code (length ``4**k``).

    Windows containing a non-ACGT base are skipped and k-mers never span contig
    boundaries, so a fragmented assembly loses only the k-1 bases at each break.
    The inner loop is vectorised, so a 5.5 Mb genome takes well under a second at k=10.
    """
    if not 1 <= k <= 15:
        raise ValueError("k must be between 1 and 15 (an array of size 4**k is used)")
    counts = np.zeros(4 ** k, dtype=np.int64)
    for s in contigs:
        a = _LUT[np.frombuffer(s.encode("ascii", "replace"), dtype=np.uint8)]
        n = a.size - k + 1
        if n <= 0:
            continue
        bad = a == 4
        a = np.where(bad, 0, a).astype(np.int64)
        cs = np.concatenate(([0], np.cumsum(bad)))
        valid = (cs[k:] - cs[:-k]) == 0  # windows free of ambiguous bases
        fwd = np.zeros(n, dtype=np.int64)
        rev = np.zeros(n, dtype=np.int64)
        for j in range(k):
            w = a[j:j + n]
            fwd = (fwd << 2) | w
            rev |= (3 - w) << (2 * j)
        counts += np.bincount(np.minimum(fwd, rev)[valid], minlength=4 ** k)
    return counts


def decode_kmer(code: int, k: int) -> str:
    """Turn a 2-bit packed code back into its DNA string."""
    return "".join("ACGT"[(int(code) >> (2 * (k - 1 - i))) & 3] for i in range(k))


def reverse_complement(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def top_variance_columns(X: np.ndarray, rows: np.ndarray, top: int,
                         block: int = 50_000) -> np.ndarray:
    """Indices of the ``top`` most variable columns of ``log1p(X)``, using ``rows`` only.

    Computed in blocks so the float copy never holds the whole matrix. Passing only
    the training rows is what keeps feature selection free of test-set leakage.
    """
    var = np.empty(X.shape[1], dtype=np.float32)
    for a in range(0, X.shape[1], block):
        var[a:a + block] = np.log1p(X[rows, a:a + block].astype(np.float32)).var(axis=0)
    top = min(top, X.shape[1])
    return np.sort(np.argpartition(var, -top)[-top:])
