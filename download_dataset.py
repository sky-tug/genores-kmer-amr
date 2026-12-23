"""Download and curate the dataset. Run this once, before the notebook.

Two stages, both resumable:

1. every laboratory-measured AMR phenotype for the species is downloaded and
   curated into one binary label per genome-antibiotic pair;
2. for one antibiotic, genomes are drawn with a fixed random seed, downloaded,
   and kept only if the assembly passes the quality filter.

    python download_dataset.py --species kp --antibiotic auto --per-class 100
    python download_dataset.py --species kp --counts-only
"""
from __future__ import annotations

import argparse
import csv
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bvbrc import (RESISTANT, SPECIES, curate_labels, fetch_amr_rows, quality_check,
                   safe_name, summarize_counts, write_run_info)


def stage_one(species_key: str, min_per_class: int, out: Path):
    """Download AMR records, curate labels, write the per-antibiotic count table."""
    sp = SPECIES[species_key]
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] Downloading laboratory-measured AMR records for {sp['name']}")
    rows = fetch_amr_rows(sp["taxon_ids"], lab_only=True)
    if not rows:
        print("  ! server-side filter returned nothing; downloading all and filtering locally")
        rows = fetch_amr_rows(sp["taxon_ids"], lab_only=False)

    if not rows:
        raise SystemExit(
            "No AMR records came back from BV-BRC. The service may be down, or the "
            "query may have been rejected — the messages above say which.")

    n_raw = len(rows)
    rows = [r for r in rows if "laboratory" in (r.get("evidence") or "").lower()]
    n_lab = len(rows)
    rows = [r for r in rows if (r.get("genome_name") or "").lower().startswith(sp["name_prefix"])]

    labels, stats = curate_labels(rows)
    table = summarize_counts(stats, min_per_class)

    with (out / f"labels_{species_key}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["genome_id", "genome_name", "antibiotic", "label"])
        w.writeheader()
        w.writerows(labels)
    with (out / f"antibiotic_counts_{species_key}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]) if table else ["antibiotic"])
        w.writeheader()
        w.writerows(table)
    write_run_info(out / f"stage1_run_info_{species_key}.json",
                   {"species": species_key, "min_per_class": min_per_class},
                   {"records_downloaded": n_raw, "records_laboratory": n_lab,
                    "records_species_checked": len(rows), "binary_pairs": len(labels)})

    print(f"\n  downloaded {n_raw} records | laboratory evidence {n_lab} | "
          f"species verified {len(rows)} | binary pairs {len(labels)}\n")
    print(f"  {'antibiotic':<32}{'resistant':>10}{'susceptible':>13}{'conflict':>10}{'minority':>10}")
    for t in table[:15]:
        print(f"  {t['antibiotic'][:31]:<32}{t['resistant']:>10}{t['susceptible']:>13}"
              f"{t['conflict']:>10}{t['minority_ratio'] * 100:>9.1f}%")
    print(f"\n  antibiotics with at least {min_per_class} genomes in each class: "
          f"{sum(t['eligible'] for t in table)}")
    return labels, table


def stage_two(species_key: str, labels, antibiotic: str, per_class: int, seed: int,
              workers: int, max_contigs: int, max_ambiguous: float, out: Path):
    """Select, download and quality-filter genomes for one antibiotic."""
    sp = SPECIES[species_key]
    if antibiotic == "auto":
        counts: dict[str, list[int]] = {}
        for r in labels:
            c = counts.setdefault(r["antibiotic"], [0, 0])
            c[int(r["label"])] += 1
        antibiotic = max(counts, key=lambda ab: min(counts[ab]))
    antibiotic = antibiotic.strip().lower()
    rows = [r for r in labels if r["antibiotic"] == antibiotic]
    if not rows:
        raise SystemExit(f"no labels for '{antibiotic}'; see "
                         f"{out / f'antibiotic_counts_{species_key}.csv'}")

    dataset = out / f"{species_key}_{safe_name(antibiotic)}"
    genome_dir = dataset / "genomes"
    genome_dir.mkdir(parents=True, exist_ok=True)

    by_class = {1: [], 0: []}
    for r in sorted(rows, key=lambda r: r["genome_id"]):  # stable order before shuffling
        by_class[int(r["label"])].append(r)
    rng = random.Random(seed)
    for cls in by_class:
        rng.shuffle(by_class[cls])

    print(f"\n[2/2] Antibiotic: {antibiotic} | candidates: "
          f"{len(by_class[1])} resistant, {len(by_class[0])} susceptible")
    if min(len(v) for v in by_class.values()) < per_class:
        print("  ! one class has fewer candidates than requested; it will keep what it has")

    selected, rejected = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for cls, cands in by_class.items():
            name = "resistant" if cls == RESISTANT else "susceptible"
            kept, i = [], 0
            while len(kept) < per_class and i < len(cands):
                chunk = cands[i:i + workers * 2]
                i += len(chunk)
                results = pool.map(
                    lambda r: quality_check(r["genome_id"], genome_dir, sp,
                                            max_contigs, max_ambiguous), chunk)
                for r, (ok, info) in zip(chunk, results):  # candidate order -> deterministic
                    if ok and len(kept) < per_class:
                        kept.append({**r, **info})
                    elif not ok:
                        rejected.append({"genome_id": r["genome_id"], "label": r["label"], **info})
                print(f"  {name}: {len(kept)}/{per_class} ready ({i} candidates tried)", end="\r")
            print()
            selected.extend(kept)

    cols = ["genome_id", "genome_name", "antibiotic", "label", "length", "contigs", "n50",
            "ambiguous_ratio", "gc"]
    with (dataset / "dataset.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(selected)
    with (dataset / "rejected.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["genome_id", "label", "reason", "length", "contigs",
                                          "n50", "ambiguous_ratio", "gc"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rejected)
    write_run_info(dataset / "stage2_run_info.json",
                   {"species": species_key, "antibiotic": antibiotic, "per_class": per_class,
                    "seed": seed, "max_contigs": max_contigs, "max_ambiguous": max_ambiguous},
                   {"selected": len(selected), "rejected": len(rejected)})

    n_r = sum(int(s["label"]) == 1 for s in selected)
    print(f"\n  kept {len(selected)} genomes ({n_r} resistant, {len(selected) - n_r} susceptible); "
          f"{len(rejected)} rejected")
    print(f"  dataset directory: {dataset}")
    print(f"\nNext: open experiment.ipynb and set DATASET_DIR = \"{dataset}\"")
    return dataset


def main():
    ap = argparse.ArgumentParser(description="Download and curate the BV-BRC dataset")
    ap.add_argument("--species", choices=SPECIES, default="kp")
    ap.add_argument("--antibiotic", default="auto",
                    help="antibiotic name, or 'auto' for the most balanced one")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    ap.add_argument("--max-contigs", type=int, default=500)
    ap.add_argument("--max-ambiguous", type=float, default=0.01)
    ap.add_argument("--min-per-class", type=int, default=100,
                    help="threshold marking an antibiotic as eligible in the count table")
    ap.add_argument("--counts-only", action="store_true", help="stop after stage 1")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    out = Path(args.out)
    labels_file = out / f"labels_{args.species}.csv"
    if labels_file.exists() and not args.counts_only:
        print(f"[1/2] Reusing {labels_file} (delete it to download again)")
        with labels_file.open() as f:
            labels = list(csv.DictReader(f))
    else:
        labels, _ = stage_one(args.species, args.min_per_class, out)
    if args.counts_only:
        return
    stage_two(args.species, labels, args.antibiotic, args.per_class, args.seed,
              args.workers, args.max_contigs, args.max_ambiguous, out)


if __name__ == "__main__":
    main()
