"""Turning a directory of assemblies into a k-mer count matrix."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from bvbrc import read_fasta
from kmers import canonical_codes, count_kmers


def build_feature_matrix(genome_ids, genome_dir: Path, k: int, cache_dir: Path | None = None,
                         progress_every: int = 20):
    """Count canonical k-mers for every genome and return ``(X, canonical)``.

    ``X`` has one row per genome, in the order given, and one column per canonical
    k-mer. Counts are stored as ``uint16`` (saturating at 65535), which keeps a
    200-genome matrix at k=10 around 200 MB. The result is cached on disk and keyed
    by k and the exact genome list, so re-running the notebook is instant.
    """
    # Genome ids such as "573.1000" must stay strings: read as numbers they lose
    # their trailing digits and no longer match a file name.
    genome_ids = [str(g) for g in genome_ids]
    canonical = canonical_codes(k)
    cache = None
    if cache_dir is not None:
        key = hashlib.sha1(("|".join(genome_ids) + f"|k{k}").encode()).hexdigest()[:10]
        cache = Path(cache_dir) / f"kmer_counts_k{k}_{key}.npz"
        if cache.exists():
            print(f"Loaded cached counts from {cache.name}")
            return np.load(cache)["counts"], canonical

    missing = [g for g in genome_ids if not (genome_dir / f"{g}.fna.gz").exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} assemblies are missing (for example {missing[0]}). "
            "Run download_dataset.py again to fetch them.")

    rows = np.empty((len(genome_ids), canonical.size), dtype=np.uint16)
    for i, gid in enumerate(genome_ids):
        counts = count_kmers(read_fasta(genome_dir / f"{gid}.fna.gz"), k)[canonical]
        rows[i] = np.minimum(counts, 65535)
        if progress_every and ((i + 1) % progress_every == 0 or i + 1 == len(genome_ids)):
            print(f"  counted {i + 1}/{len(genome_ids)} genomes")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, counts=rows)
    return rows, canonical
