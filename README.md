# Predicting meropenem resistance in *Klebsiella pneumoniae* from genome k-mers

A classifier given no gene catalogue, no annotation and no biological prior recovered
***bla*KPC** — the carbapenemase that actually causes the resistance it was asked to predict.

This repository is the Stage-2 baseline of **GenoRes**, a graduation project at Gazi
University on predicting antibiotic resistance from bacterial genomes. It was submitted as the
CENG461 Bioinformatics term project.

---

## The result

200 *K. pneumoniae* genomes (100 resistant, 100 susceptible to meropenem), each represented
only by the counts of its 524,800 canonical 10-mers. Stratified 5-fold cross-validation,
repeated 3 times.

| Model | ROC-AUC | F1 | Sensitivity | Specificity | Balanced acc. |
|---|---|---|---|---|---|
| majority baseline | 0.500 | 0.667 | 1.000 | 0.000 | 0.500 |
| logistic regression | 0.916 ± 0.033 | 0.829 | 0.813 | 0.853 | 0.833 |
| **XGBoost** | **0.937 ± 0.033** | **0.865** | 0.833 | 0.907 | 0.870 |

Read the baseline row carefully: it scores F1 = 0.667 and *perfect* sensitivity while having
learned nothing, because it calls every genome resistant. Its specificity of zero is the only
thing that gives it away. That is why sensitivity and specificity are reported separately
rather than as one accuracy figure.

![ROC curves and per-fold spread](figures/fig3_roc.png)

---

## What the model actually used

Feature importance is a model's opinion of itself, so the top 40 k-mers were re-tested
independently with **Fisher's exact test** and **Benjamini–Hochberg** correction. 27 reach
*q* < 0.05 — but they are not 27 independent signals. Reassembled by their overlaps they
collapse into three contigs sharing one core:

```
CCGTCTAGTTC
  TCTAGTTCTGC
  GCTAGTTCTGC
```

The merged 11-base sequence is carried by **67 of 100 resistant** genomes and **3 of 100
susceptible** ones — an odds ratio of about 66.

Extracted with 5 kb of context on each side and submitted to CARD's Resistance Gene
Identifier, it returns:

| Genome | Gene | Identity | Coverage | Cut-off |
|---|---|---|---|---|
| 573.98527 | *bla*<sub>KPC-2</sub> | 100 % | 882 / 882 bp | Perfect |
| 573.97937 | *bla*<sub>KPC-3</sub> | 100 % | 882 / 882 bp | Perfect |
| 573.98004 | *bla*<sub>KPC-3</sub> | 100 % | 882 / 882 bp | Perfect |

The highest-gain k-mer sits at **bases 15–25 of the 882 bp coding sequence**, at the same
position in all three genomes. The model did not find something *near* the gene. It found
something *inside* it.

> A first attempt on a 611 bp window returned nothing. That was a methodological artefact,
> not a finding: the window was too short to contain a complete reading frame, so the gene
> caller had nothing to call. It is reported here because it is a mistake worth not repeating.

---

## The caveat — please read this before quoting 0.937

Cross-validation assumes held-out samples are independent of training samples. Bacteria
reproduce clonally, and public databases fill with near-identical isolates of successful
resistant lineages. A model can therefore succeed by recognising *the lineage* rather than the
mechanism — and fail on the next outbreak strain.

| Statistic | Value |
|---|---|
| Nearest relative shares phenotype | **80.5 %** |
| Chance level | 49.7 % |
| Closest pair (Jaccard distance) | 0.0003 |
| Near-identical pairs (< 0.02) | 23 of 19,900 |

**0.937 is an upper bound**, not an estimate of performance on a genuinely novel isolate. The
honest test is a split that keeps related genomes within one fold — a change to the protocol,
not to the model. That is scheduled work, not a result here.

![Genome relatedness and phenotype](figures/fig7_population_structure.png)

---

## Method in brief

- **Representation.** Every 10-mer, collapsed with its reverse complement so the vector does
  not depend on assembly orientation: (4¹⁰ + 4⁵) / 2 = **524,800** features. Ambiguous bases
  are skipped; words never cross a contig boundary.
- **An observation we did not expect.** An average genome contains 94.2 % of all possible
  10-mers, and 447,966 appear in all 200 genomes. At this word length *presence* carries
  almost no information — the models work on abundance. A longer word (k = 12–15) would
  restore presence/absence structure.
- **Leakage control.** Keeping 20,000 of 524,800 features is itself a model decision, so
  selection runs **inside each fold**, on training rows only.
- **Curation.** 164,499 laboratory-measured records → 102,026 binary pairs, under three rules:
  laboratory evidence only (BV-BRC publishes its own model's predictions in the same table),
  conflicting pairs discarded (48), intermediate excluded (43,318).
- **Antibiotic choice.** Ranked by the size of the *minority* class, since that is what limits
  learning. Meropenem won automatically, with 2,790 resistant against 3,447 susceptible.

---

## Interactive explorer

`genores_explorer_offline.html` is a single self-contained file — no server, no network, no
install. Open it in a browser to move the decision threshold and watch the confusion matrix
recompute, recolour the genome map by phenotype / prediction / correctness / KPC carriage, and
open any individual genome. It is driven by the exported predictions, so it reproduces the
numbers above exactly.

---

## Reproducing

Python 3.11+ on Linux. The genome assemblies are **not** in this repository — they are public
and the code downloads them, with a fixed seed, so the same command rebuilds the identical
200-genome dataset. The exact identifiers used are in `data/kp_meropenem/dataset.csv`.

```bash
pip install -r requirements.txt
python -m pytest -q                       # 12 unit tests

python download_dataset.py stage_one --species kp
python download_dataset.py stage_two --species kp --antibiotic meropenem

jupyter lab experiment.ipynb              # Run All — ~25 min, produces every figure
python locate_locus.py                    # FASTA for BLAST / CARD-RGI
```

`experiment.ipynb` is the deliverable; everything else is machinery it calls. The copy here is
executed, so all figures and numbers are visible without running anything.

### Layout

```
experiment.ipynb        the experiment and its write-up, 31 cells
download_dataset.py     BV-BRC retrieval and curation (cursor-based pagination)
bvbrc.py                API access, label curation, assembly quality control
kmers.py                canonical k-mer counting (vectorised, ~0.2 s per 5.6 Mb genome)
features.py             feature matrix with content-addressed caching
evaluation.py           metrics, cross-validation, Fisher/BH, Jaccard, PCoA
plotting.py             the seven figures
locate_locus.py         overlap assembly of significant k-mers, genome-wide search
export_explorer.py      writes the explorer's data file
tests/test_core.py      12 tests over the paths that fail silently
data/                   dataset manifest, counts and run metadata (no genomes)
results/                metrics, k-mer association table, RGI output, explorer data
figures/                the seven figures
```

A note on `download_dataset.py`: BV-BRC no longer supports deep offset paging and stops at
100,000 records. The client uses cursor-based pagination via the `X-Cursor-Mark` header, and
percent-encodes the token because it contains `+` and `/`. Without that, retrieval silently
truncates.

---

## Data sources

- **BV-BRC** — genomes and laboratory-measured phenotypes. Olson et al. (2023), *Nucleic Acids
  Research* 51(D1), D678–D689. <https://www.bv-brc.org/>
- **CARD / RGI** — resistance gene catalogue. Alcock et al. (2023), *Nucleic Acids Research*
  51(D1), D690–D699. <https://card.mcmaster.ca/>
- **NCBI BLAST** — Altschul et al. (1990), *Journal of Molecular Biology* 215(3), 403–410.

Method precursors: Davis et al. (2016) *Sci Rep* 6:27930 and Nguyen et al. (2018) *Sci Rep*
8:421 for k-mer resistance prediction; Chen & Guestrin (2016) for XGBoost; Hu et al. (2024)
*Brief Bioinform* 25(3):bbae206 on why evaluation protocol dominates reported performance.

---

## Authors

Roujina Ghasemi · Sama Orujova · Yusuf Göktuğ Akyol
Department of Computer Engineering, Gazi University — 2026–2027

Roujina owns data acquisition and the catalogue scan; Sama owns the k-mer representation, the
splits and the models; Göktuğ owns the evaluation framework, the association testing and the
locus reconstruction.

## Status and reuse

Coursework, shared so the results can be checked and reproduced. No licence is granted yet —
the three authors will agree one. If you want to build on it, open an issue.

**This is a research and decision-support tool.** It does not diagnose, it does not recommend
treatment, and it is not a medical device.

## Ekip

CENG461 dönem projesi ekibi:

- Y. G. Akyol (@sky-tug)
- R. Ghasemi (@RoujinaGh)
- S. Orujova (@sema0rucova)
