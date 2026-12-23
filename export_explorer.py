"""Export the finished experiment as one JSON file, for the interactive explorer.

This runs inside the notebook's own kernel, so it needs no recomputation. Add a
cell at the bottom of experiment.ipynb and run:

    %run -i export_explorer.py

The -i matters: it runs the script in the notebook's namespace, so it can see the
variables the experiment already built. If the kernel has been restarted since
the run, re-run the notebook first (the k-mer counts are cached, so it is quick).
"""
import json
from pathlib import Path

import numpy as np

import evaluation
from kmers import decode_kmer


def _clean(o):
    """JSON has no NaN or Infinity; turn both into null and round the rest."""
    if isinstance(o, float):
        return None if (o != o or o in (float("inf"), float("-inf"))) else round(o, 6)
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return _clean(float(o))
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


missing = [n for n in ("data", "y", "oof", "assoc", "canonical", "X", "coords",
                       "explained", "fold_rows", "K", "ANTIBIOTIC", "RESULT_DIR")
           if n not in globals()]
if missing:
    raise SystemExit(
        "These variables are not in the notebook's memory: " + ", ".join(missing) +
        "\nRun the notebook from the top (Kernel > Restart Kernel and Run All Cells), "
        "then run this again.")

TOP = [r for r in assoc if r["q_value"] < 0.05][:12]            # noqa: F821
lookup = {int(c): i for i, c in enumerate(canonical)}           # noqa: F821
present = X[:, [lookup[int(r["code"])] for r in TOP]] > 0       # noqa: F821

export = {
    "antibiotic": ANTIBIOTIC,                                   # noqa: F821
    "k": int(K),                                                # noqa: F821
    "n_splits": int(globals().get("N_SPLITS", 5)),
    "n_repeats": int(globals().get("N_REPEATS", 3)),
    "models": list(oof),                                        # noqa: F821
    "summary": evaluation.summarize(fold_rows),                 # noqa: F821
    "folds": fold_rows,                                         # noqa: F821
    "explained": [float(e) for e in explained[:2]],             # noqa: F821
    "kmers": [{"kmer": decode_kmer(r["code"], K),               # noqa: F821
               "q": r["q_value"], "odds_ratio": r["odds_ratio"],
               "frac_resistant": r["frac_resistant"],
               "frac_susceptible": r["frac_susceptible"],
               "present_resistant": r["present_resistant"],
               "present_susceptible": r["present_susceptible"]} for r in TOP],
    "genomes": [
        {"id": str(row.genome_id), "label": int(row.label), "length": int(row.length),
         "contigs": int(row.contigs), "n50": int(row.n50), "gc": float(row.gc),
         "x": float(coords[i, 0]), "y": float(coords[i, 1]),                    # noqa: F821
         "p": {m: float(np.nanmean(oof[m][:, i])) for m in oof},                # noqa: F821
         "carries": [bool(v) for v in present[i]]}
        for i, row in enumerate(data.itertuples())                              # noqa: F821
    ],
}

_path = Path(RESULT_DIR) / "explorer_data.json"                 # noqa: F821
_path.write_text(json.dumps(_clean(export), allow_nan=False))
print(f"Wrote {_path} — {len(export['genomes'])} genomes, {len(export['kmers'])} k-mers, "
      f"{_path.stat().st_size / 1024:.0f} KB")
