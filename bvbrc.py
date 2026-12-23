"""BV-BRC access, label curation and assembly quality control.

The BV-BRC Data API is queried over HTTP with RQL expressions. Genome assemblies
are fetched as FASTA through the ``application/dna+fasta`` accept header, because
the former FTP genome directory is no longer served.
"""
from __future__ import annotations

import gzip
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

API = "https://www.bv-brc.org/api"

RESISTANT, SUSCEPTIBLE = 1, 0

#: Species configuration. ``taxon_ids`` are the genome-level taxa used by BV-BRC;
#: ``name_prefix`` is a client-side guard so a stray taxon never leaks another
#: species into the dataset; ``length_range`` is the accepted assembly size.
SPECIES = {
    "kp": {
        "name": "Klebsiella pneumoniae",
        "taxon_ids": [573, 72407],
        "name_prefix": "klebsiella pneumoniae",
        "length_range": (4_500_000, 7_000_000),
    },
    "ec": {
        "name": "Escherichia coli",
        "taxon_ids": [562],
        "name_prefix": "escherichia coli",
        "length_range": (4_000_000, 6_500_000),
    },
}

AMR_FIELDS = ["genome_id", "genome_name", "taxon_id", "antibiotic", "resistant_phenotype",
              "evidence", "laboratory_typing_method", "testing_standard"]
PAGE_SIZE = 25000


# --------------------------------------------------------------------------- HTTP
class ClientError(RuntimeError):
    """A 4xx answer other than 429: the query is wrong, so retrying will not help."""


def http_get(url: str, accept: str, stream: bool = False, timeout: int = 120, tries: int = 5):
    """GET with retries on 429, 5xx and network errors. Returns a ``requests.Response``."""
    import requests

    last_err = None
    for attempt in range(tries):
        try:
            r = requests.get(url, headers={"Accept": accept}, stream=stream, timeout=timeout)
        except requests.RequestException as e:
            last_err = e
            time.sleep(2 ** attempt * 2)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            wait = float(r.headers.get("Retry-After", 2 ** attempt * 3))
            print(f"  ! server returned {r.status_code}, waiting {wait:.0f} s")
            last_err = f"HTTP {r.status_code}"
            time.sleep(wait)
            continue
        if r.status_code >= 400:
            raise ClientError(f"HTTP {r.status_code}: {r.text[:200]}")
        return r
    raise RuntimeError(f"Request failed: {url}\n  last error: {last_err}")


# --------------------------------------------------------------------------- labels
def _page_with_cursor(base: str) -> list[dict]:
    """Walk a result set with cursor paging.

    ``cursor(*)`` starts the walk; each response carries the token for the next
    page in its ``X-Cursor-Mark`` header, which goes back as ``cursor(TOKEN)``.
    The token can contain '+' and '/', so it has to be percent-encoded or the
    server rejects the request. Offset paging is capped server-side (a request
    past roughly 100,000 rows returns HTTP 400), so this is the only way to
    retrieve a large result set in full.
    """
    rows, mark, seen = [], "*", set()
    while True:
        expr = "cursor(*)" if mark == "*" else f"cursor({quote(mark, safe='')})"
        r = http_get(f"{base}&{expr}&limit({PAGE_SIZE})", accept="application/json")
        batch = r.json()
        rows.extend(batch)
        print(f"  {len(rows):>7} records downloaded")
        next_mark = r.headers.get("X-Cursor-Mark")
        # the walk is over when the server stops advancing the mark or runs dry
        if not batch or not next_mark or next_mark == mark or next_mark in seen:
            return rows
        seen.add(mark)
        mark = next_mark


def _page_with_offset(base: str) -> list[dict]:
    """Offset paging, kept only as a fallback: the server stops it near 100,000 rows."""
    rows, offset = [], 0
    while True:
        try:
            r = http_get(f"{base}&limit({PAGE_SIZE},{offset})", accept="application/json")
        except ClientError as e:
            # Returning a truncated list beats losing everything: the counts are
            # still usable for choosing an antibiotic, as long as that is said out loud.
            print(f"  ! the server stopped paging after {len(rows):,} records ({e})")
            print("  ! THE LABEL COUNTS BELOW ARE INCOMPLETE")
            return rows
        batch = r.json()
        rows.extend(batch)
        print(f"  {len(rows):>7} records downloaded")
        if len(batch) < PAGE_SIZE:
            return rows
        offset += PAGE_SIZE


def fetch_amr_rows(taxon_ids: list[int], lab_only: bool = True) -> list[dict]:
    """Download every AMR phenotype record for the given taxa."""
    base = f"{API}/genome_amr/?in(taxon_id,({','.join(map(str, taxon_ids))}))"
    if lab_only:
        base += "&eq(evidence,Laboratory%20Method)"
    base += f"&select({','.join(AMR_FIELDS)})"

    # Cursor paging needs a total order. The sort expression supplies one, and the
    # API appends its own unique-key tiebreaker; if the server rejects the sort,
    # the walk is retried without it before giving up on cursors altogether.
    for sort_expr in ("&sort(+id)", ""):
        try:
            return _page_with_cursor(base + sort_expr)
        except ClientError as e:
            print(f"  ! cursor paging rejected ({e})")
    print("  ! falling back to offset paging, which stops at about 100,000 records")
    return _page_with_offset(base + "&sort(+id)")


def normalize_phenotype(value: str | None) -> str:
    """Map a BV-BRC ``resistant_phenotype`` string to 'R', 'S' or 'other'."""
    v = (value or "").strip().lower()
    if v == "resistant":
        return "R"
    if v == "susceptible":
        return "S"
    return "other"  # intermediate, nonsusceptible, susceptible-dose dependent, empty


def curate_labels(rows):
    """Collapse raw AMR records into one binary label per (genome, antibiotic).

    Three curation rules are applied, following the project's requirements:

    * a pair carrying both a resistant and a susceptible record is a **conflict**
      and is discarded entirely, because there is no principled way to choose;
    * a pair with only intermediate-type records is counted but kept out of the
      binary dataset;
    * everything else becomes one row with ``label`` 1 (resistant) or 0 (susceptible).

    Returns ``(labels, stats)``.
    """
    groups: dict[tuple[str, str], dict] = {}
    for r in rows:
        key = (str(r["genome_id"]), r["antibiotic"].strip().lower())
        g = groups.setdefault(key, {"name": r.get("genome_name", ""), "seen": set()})
        g["seen"].add(normalize_phenotype(r.get("resistant_phenotype")))

    labels, stats = [], {}
    for (gid, ab), g in groups.items():
        s = stats.setdefault(ab, {"R": 0, "S": 0, "conflict": 0, "other": 0})
        has_r, has_s = "R" in g["seen"], "S" in g["seen"]
        if has_r and has_s:
            s["conflict"] += 1
        elif has_r or has_s:
            s["R" if has_r else "S"] += 1
            labels.append({"genome_id": gid, "genome_name": g["name"], "antibiotic": ab,
                           "label": RESISTANT if has_r else SUSCEPTIBLE})
        else:
            s["other"] += 1
    return labels, stats


def summarize_counts(stats: dict, min_per_class: int) -> list[dict]:
    """Per-antibiotic count table, most balanced first."""
    table = []
    for ab, s in stats.items():
        minority, total = min(s["R"], s["S"]), s["R"] + s["S"]
        table.append({"antibiotic": ab, "resistant": s["R"], "susceptible": s["S"],
                      "total_binary": total, "conflict": s["conflict"], "other": s["other"],
                      "minority_ratio": round(minority / total, 3) if total else 0.0,
                      "eligible": minority >= min_per_class})
    table.sort(key=lambda t: min(t["resistant"], t["susceptible"]), reverse=True)
    return table


# --------------------------------------------------------------------------- genomes
def download_genome(genome_id: str, dest: Path) -> Path:
    """Download every contig of one genome as gzipped FASTA. Cached on disk."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = f"{API}/genome_sequence/?eq(genome_id,{genome_id})&limit(25000)"
    r = http_get(url, accept="application/dna+fasta", stream=True, timeout=300)
    tmp = dest.with_suffix(".part")
    with gzip.open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            f.write(chunk)
    with gzip.open(tmp, "rt") as f:
        if f.read(1) != ">":
            tmp.unlink()
            raise RuntimeError("empty or non-FASTA response")
    tmp.rename(dest)
    return dest


def read_fasta(path: Path) -> list[str]:
    """Read a FASTA file (optionally gzipped) and return contig sequences, upper case."""
    opener = gzip.open if str(path).endswith(".gz") else open
    contigs, cur = [], []
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if cur:
                    contigs.append("".join(cur).upper())
                cur = []
            else:
                cur.append(line.strip())
    if cur:
        contigs.append("".join(cur).upper())
    return contigs


def assembly_qc(contigs: list[str]) -> dict:
    """Assembly statistics used by the quality filter: size, fragmentation, ambiguity, GC."""
    total = sum(len(c) for c in contigs)
    acgt = sum(c.count("A") + c.count("C") + c.count("G") + c.count("T") for c in contigs)
    gc = sum(c.count("G") + c.count("C") for c in contigs)
    n50 = 0
    if total:
        half, acc = total / 2, 0
        for length in sorted((len(c) for c in contigs), reverse=True):
            acc += length
            if acc >= half:
                n50 = length
                break
    return {"length": total, "contigs": len(contigs), "n50": n50,
            "ambiguous_ratio": round(1 - acgt / total, 6) if total else 1.0,
            "gc": round(gc / acgt, 4) if acgt else 0.0}


def quality_check(genome_id: str, genome_dir: Path, species: dict,
                  max_contigs: int, max_ambiguous: float):
    """Download one genome and apply the quality filter. Returns ``(passed, info)``."""
    try:
        path = download_genome(genome_id, genome_dir / f"{genome_id}.fna.gz")
        qc = assembly_qc(read_fasta(path))
    except Exception as e:  # noqa: BLE001 - any failure simply rejects this genome
        return False, {"reason": f"download: {e}".splitlines()[0][:120]}
    lo, hi = species["length_range"]
    if not lo <= qc["length"] <= hi:
        return False, {**qc, "reason": "assembly length outside expected range"}
    if qc["contigs"] > max_contigs:
        return False, {**qc, "reason": "too many contigs"}
    if qc["ambiguous_ratio"] > max_ambiguous:
        return False, {**qc, "reason": "ambiguous base ratio too high"}
    return True, qc


# --------------------------------------------------------------------------- bookkeeping
def write_run_info(path: Path, args: dict, extra: dict | None = None) -> None:
    """Version stamp: arguments, library versions and time, so a run can be reproduced."""
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "pandas", "sklearn", "xgboost", "scipy", "matplotlib", "requests"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    info = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "args": args, "versions": versions}
    if extra:
        info.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False))


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")
